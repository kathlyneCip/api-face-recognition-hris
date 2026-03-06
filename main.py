from fastapi import FastAPI, File, UploadFile, Form
import cv2
import numpy as np
import uvicorn
import os
from deepface import DeepFace
import urllib.request

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "AI Face Server is Running! 🚀"}

def is_real_3d_face(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. SCREEN EDGE DETECTION (Phone/Monitor Frame)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_area = img.shape[0] * img.shape[1]
    for c in contours:
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * perimeter, True)
        # If a large rectangular shape is detected in the frame
        if 4 <= len(approx) <= 6 and cv2.contourArea(c) > img_area * 0.15:
            print("❌ FAILED: Screen frame detected (Phone/Monitor).")
            return False

    # 2. DYNAMIC RANGE DETECTION (Anti-Video Call)
    # A photo of a screen will have a narrow color spectrum (Color Banding).
    # A real human face in a real environment has a rich, wide dynamic range.
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    non_zero_bins = np.count_nonzero(hist)
    print(f"Dynamic Range Detail: {non_zero_bins}/256")
    
    # If the dynamic range is too poor (< 75), it's a screen recording / video call!
    if non_zero_bins < 75: 
        print("❌ FAILED: Very low dynamic range. Indication of screen recording / Video Call!")
        return False

    # 3. GLARE DETECTION (Specular Reflection)
    # Screens (glass) reflect light extremely well causing large absolute white patches.
    _, glare_mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)
    glare_percentage = (cv2.countNonZero(glare_mask) / img_area) * 100
    print(f"Glass Glare Percentage: {glare_percentage:.2f}%")
    
    # Tolerance set to 7.0%. Normal skin/glasses reflection is fine.
    # Blocked if the glare is massive (like a mirror reflection from another phone).
    if glare_percentage > 7.0:
        print("❌ FAILED: Excessive glass glare detected (Phone/Tablet screen)!")
        return False
        
    print("✅ LIVENESS PASSED: Genuine 3D face detected (Good dynamic range & normal reflection).")
    return True

# --- ENDPOINT 1: LIVENESS ---
@app.post("/api/face/liveness/")
async def check_liveness(file: UploadFile = File(...)):
    print(f"\n[1] Receiving liveness photo: {file.filename}")
    image_bytes = await file.read()
    
    if not is_real_3d_face(image_bytes):
        return {
            "status": "failed", 
            "message": "Verification Denied! Video call screen or printed photo detected.", 
            "data": {"is_live": False}
        }
    else:
        return {
            "status": "success", 
            "message": "Liveness check passed successfully.",
            "data": {"is_live": True}
        }

# --- ENDPOINT 2: COMPARE ---
@app.post("/api/face/compare/")
async def compare_faces(url_source: str = Form(...), file_target: UploadFile = File(...)):
    print(f"\n[2] Processing face match for URL: {url_source}")
    image_bytes = await file_target.read()
    
    # Double check liveness to be absolutely safe
    if not is_real_3d_face(image_bytes):
         return {
             "is_same_person": False, 
             "status": "failed", 
             "message": "Verification Denied! Spoofing attempt detected."
         }
         
    temp_camera_path = "temp_camera.jpg"
    temp_reference_path = "temp_reference.jpg"
    
    try:
        with open(temp_camera_path, "wb") as buffer:
            buffer.write(image_bytes)
            
        req = urllib.request.Request(url_source, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(temp_reference_path, 'wb') as out_file:
            out_file.write(response.read())
            
        result = DeepFace.verify(
            img1_path=temp_reference_path, 
            img2_path=temp_camera_path,
            enforce_detection=False
        )
        
        is_same_person = result["verified"]
        
        if is_same_person:
            return {"is_same_person": True, "status": "success", "message": "Face matched successfully."}
        else:
            return {"is_same_person": False, "status": "failed", "message": "Face does not match the database."}
            
    except Exception as e:
        return {"is_same_person": False, "status": "error", "message": f"System Error: {str(e)}"}
        
    finally:
        # Cleanup temporary files
        if os.path.exists(temp_camera_path): os.remove(temp_camera_path)
        if os.path.exists(temp_reference_path): os.remove(temp_reference_path)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

    #test
    