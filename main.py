import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity
import warnings
# Suppress warnings and TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
# ---------------------------
# Preprocessor (Texture Robust)
# ---------------------------
class StrictSignaturePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
    def preprocess(self, image_path):
        # 1. Read Image
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        # 2. Handle Alpha Channel
        if image.shape[-1] == 4:
            b, g, r, a = cv2.split(image)
            bg = np.ones_like(b) * 255
            alpha = a.astype(float) / 255.0
            for c in [b, g, r]:
                c[:] = (c.astype(float) * alpha + bg.astype(float) * (1 - alpha)).astype(np.uint8)
            image = cv2.merge([b, g, r])
        # 3. Convert to Grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        # 4. Background Handling (Robust to Texture)
        # Invert if background is light
        h, w = gray.shape
        border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        median_bg = np.median(border_pixels)
        if median_bg > 127:
            gray = cv2.bitwise_not(gray) # Now background is dark, signature is light
        # 5. Adaptive Thresholding (Crucial for Chalkboard/Texture)
        # Gaussian Blur to remove high-freq noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # Adaptive Threshold
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        
        # Clean up noise (morphology)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        # 6. ROI Extraction
        coords = cv2.findNonZero(binary)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            pad = 10
            x = max(0, x - pad); y = max(0, y - pad)
            w = min(binary.shape[1] - x, w + 2*pad)
            h = min(binary.shape[0] - y, h + 2*pad)
            binary = binary[y:y+h, x:x+w]
            # Create a clean grayscale from the binary mask
            # This removes the texture from the original image completely
            gray_crop = binary # Use the binary image as the "clean" grayscale
        else:
            gray_crop = gray
        # 7. Resize
        resized_bin = cv2.resize(binary, self.target_size, interpolation=cv2.INTER_AREA)
        resized_gray = cv2.resize(gray_crop, self.target_size, interpolation=cv2.INTER_AREA)
        # 8. Structural Analysis
        total_pixels = resized_bin.size
        signature_pixels = np.sum(resized_bin > 0)
        density = signature_pixels / total_pixels
        
        M = cv2.moments(resized_bin)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            mass_disp = np.sqrt((cX - 112)**2 + (cY - 112)**2) / 112.0
        else:
            mass_disp = 0.0
        processed_img = resized_gray.astype('float32') / 255.0
        return processed_img, resized_bin, density, mass_disp
# ---------------------------
# Feature Extractor (MobileNetV2)
# ---------------------------
class SignatureFeatureExtractor:
    def __init__(self, input_shape=(224, 224, 3)):
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        self.model = Model(inputs=base_model.input, outputs=x)
    def extract(self, img_gray):
        img_rgb = np.stack((img_gray,)*3, axis=-1)
        img_rgb = (img_rgb * 2.0) - 1.0
        batch = np.expand_dims(img_rgb, axis=0)
        features = self.model.predict(batch, verbose=0)
        features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-10)
        return features
# ---------------------------
# Verifier (Refined Tiers)
# ---------------------------
class StrictOneShotVerifier:
    def __init__(self):
        self.preprocessor = StrictSignaturePreprocessor(target_size=(224, 224))
        self.feature_extractor = SignatureFeatureExtractor(input_shape=(224, 224, 3))
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.genuine_data = None
    def set_genuine_signature(self, image_path):
        p_img, p_bin, dens, mass = self.preprocessor.preprocess(image_path)
        emb = self.feature_extractor.extract(p_img)
        kp, des = self.orb.detectAndCompute(p_bin, None)
        
        self.genuine_data = {
            'image': p_img, 'binary': p_bin, 'embedding': emb,
            'keypoints': kp, 'descriptors': des, 'density': dens, 'mass': mass
        }
        print(f"Genuine signature set. Density: {dens:.3f}, Mass Disp: {mass:.3f}")
    def verify_signature(self, test_image_path):
        if self.genuine_data is None:
            raise ValueError("Set genuine signature first.")
        t_img, t_bin, t_dens, t_mass = self.preprocessor.preprocess(test_image_path)
        
        # 1. ORB Feature Matching
        t_kp, t_des = self.orb.detectAndCompute(t_bin, None)
        orb_matches = 0
        if self.genuine_data['descriptors'] is not None and t_des is not None:
            matches = self.bf.match(self.genuine_data['descriptors'], t_des)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = [m for m in matches if m.distance < 50] # Relaxed hamming dist slightly
            orb_matches = len(good_matches)
        
        # 2. CNN Feature Distance
        t_emb = self.feature_extractor.extract(t_img)
        nn_dist = float(np.linalg.norm(self.genuine_data['embedding'] - t_emb))
        
        # 3. Structural Similarity
        dens_diff = abs(self.genuine_data['density'] - t_dens)
        
        # --- REFINED TIERED DECISION LOGIC ---
        status = "UNKNOWN"
        confidence = 0.0
        reasons = []
        tier_passed = None
        # Tier 1: Identity / Exact Match
        if orb_matches > 50:
            status = "✓ GENUINE"
            confidence = 1.0
            tier_passed = "Tier 1 (Identity)"
            reasons.append(f"Exact geometric match (ORB: {orb_matches} > 50)")
        
        # Tier 1.5: Strong Geo + Lenient Visual (Fixes Chalkboard/Texture issues)
        # If we have >30 matches, it's definitely the same structure. 
        # We allow higher CNN dist (up to 0.65) to account for texture noise.
        elif orb_matches > 30 and nn_dist < 0.65:
            status = "✓ GENUINE"
            confidence = 0.9
            tier_passed = "Tier 1.5 (High Geo + Lenient Visual)"
            reasons.append(f"Strong geometric match (ORB: {orb_matches}) overrides texture noise (Dist: {nn_dist:.2f})")
        # Tier 2: Moderate Geo + Reasonable Visual
        elif orb_matches > 15 and nn_dist < 0.45:
            status = "✓ GENUINE"
            confidence = 0.8
            tier_passed = "Tier 2 (Moderate Geo + Visual)"
            reasons.append(f"Good geometric match (ORB: {orb_matches}) verified by visual (Dist: {nn_dist:.2f})")
            
        # Tier 3: High Visual Similarity (No Geo required)
        elif nn_dist < 0.25:
            status = "✓ GENUINE"
            confidence = 1.0 - (nn_dist / 0.25)
            tier_passed = "Tier 3 (Visual)"
            reasons.append(f"High visual similarity (Dist: {nn_dist:.3f})")
        # Fallback: Forgery
        else:
            status = "✗ FORGED"
            confidence = min(1.0, nn_dist)
            tier_passed = "None (Failed)"
            reasons.append(f"Failed all tiers.")
            reasons.append(f"ORB: {orb_matches} (Needs >50, >30, or >15+Visual)")
            reasons.append(f"CNN Dist: {nn_dist:.3f} (Needs <0.25, <0.45, or <0.65)")
        confidence = max(0.0, min(1.0, confidence))
        self._display_results(self.genuine_data['image'], t_img, status, confidence, reasons, orb_matches, nn_dist, tier_passed)
        
        return {'status': status, 'confidence': confidence, 'orb_matches': orb_matches, 'dist': nn_dist}
    def _display_results(self, gen_img, test_img, status, conf, reasons, orb, dist, tier):
        fig, ax = plt.subplots(1, 3, figsize=(16, 6))
        
        ax[0].imshow(gen_img, cmap='gray')
        ax[0].set_title("Reference (Processed)")
        ax[0].axis('off')
        
        ax[1].imshow(test_img, cmap='gray')
        ax[1].set_title("Test Image (Processed)")
        ax[1].axis('off')
        
        color = 'green' if 'GENUINE' in status else 'red'
        bg_color = '#e6ffe6' if 'GENUINE' in status else '#ffe6e6'
        
        text = f"RESULT: {status}\n"
        text += f"Confidence: {conf*100:.1f}%\n"
        text += f"Tier Passed: {tier}\n\n"
        text += f"Metrics:\n"
        text += f"- ORB Matches: {orb}\n"
        text += f"- CNN Dist: {dist:.3f}\n\n"
        text += "Analysis:\n" + "\n".join([f"- {r}" for r in reasons])
        
        ax[2].text(0.05, 0.95, text, transform=ax[2].transAxes, fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.5))
        ax[2].axis('off')
        
        plt.tight_layout()
        plt.show()
if __name__ == "__main__":
    verifier = StrictOneShotVerifier()
    
    if IN_COLAB:
        print("STEP 1: Upload GENUINE signature")
        gen = files.upload()
        if gen:
            verifier.set_genuine_signature(list(gen.keys())[0])
            
            print("\nSTEP 2: Upload TEST signatures")
            tests = files.upload()
            for t in tests.keys():
                verifier.verify_signature(t)
    else:
        print("Local mode.")