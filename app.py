from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from gradio_client import Client, handle_file
import requests
import re
import os
import shutil

app = FastAPI(title="Car Try-On API", version="1.0")

# ── Car TryOn Predictor Class ──────────────────────────────────────────────────
class CarTryOnPredictor:
    def __init__(self, space_name: str):
        # ربط الـ Client وتحديد الـ Timeout لـ 300 ثانية لمنع الـ Crash
        self.client = Client(space_name, httpx_kwargs={"timeout": 300})
        
    def predict(self, user_image_path: str, product_image_url: str) -> dict:
        # إرسال الصورتين والـ Prompt المخصص إلى موديل الـ AI
        result = self.client.predict(
            input_image1=handle_file(user_image_path),
            input_image2=product_image_url,
            input_image3=handle_file(user_image_path),
            prompt="""
            Install the modification from image 2 onto the car in image 1.
            Keep the car body, lighting, perspective unchanged.
            Make it realistic and seamless.
            """,
            aspect_ratio="Auto",
            api_name="/multi_image_edit_interface"
        )

        # استخراج رابط الصورة الناتجة من الـ HTML المرتجع
        html_content = result[0]
        match = re.search(r"src='([^']+)'", html_content)
        
        if not match:
            raise ValueError("Failed to extract image URL from AI response.")
            
        return {
            "result_image_url": match.group(1),
            "raw_html": html_content
        }

# تعريف الـ Predictor
predictor = CarTryOnPredictor("selfit-camera/Omni-Image-Editor")

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return {
        "status": "Online",
        "message": "Car Try-On Modification API is Live!",
        "endpoints": {
            "tryon": "/car-tryon/{product_id} (POST)",
            "health": "/api/health (GET)"
        }
    }

@app.get("/api/health")
async def health():
    return {"status": "ok", "gradio_client_connected": True}

@app.post("/car-tryon/{product_id}")
async def car_tryon(product_id: int, image: UploadFile = File(...)):
    # 1. حفظ صورة المستخدم مؤقتاً
    user_image_path = f"/tmp/{image.filename}"
    try:
        with open(user_image_path, "wb") as f:
            f.write(await image.read())
            
        # 2. جلب صورة المنتج من الـ API الخارجي
        product_api_url = f"https://cargo-project-production.up.railway.app/api/product/{product_id}"
        product_response = requests.get(product_api_url)
        
        if product_response.status_code != 200:
            raise HTTPException(status_code=404, detail=f"Product ID {product_id} not found in database.")
            
        product_data = product_response.json()
        product_image_url = product_data.get("image")
        
        if not product_image_url:
            raise HTTPException(status_code=422, detail="Product found but contains no image URL.")

        # 3. عمل الـ Prediction من خلال الـ Class
        report = predictor.predict(user_image_path, product_image_url)
        
        # 4. إرجاع النتيجة بشكل منظم ومحمي
        return JSONResponse(status_code=200, content={
            "success": True,
            "product_id": product_id,
            "input_filename": image.filename,
            "result_image": report["result_image_url"]
        })

    except HTTPException as http_err:
        return JSONResponse(status_code=http_err.status_code, content={"success": False, "error": http_err.detail})
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})
        
    finally:
        # تنظيف: مسح صورة المستخدم الأصلية فوراً لتوفير المساحة منعاً لملء السيرفر
        if os.path.exists(user_image_path):
            os.remove(user_image_path)