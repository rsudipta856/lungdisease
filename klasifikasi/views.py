from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.conf import settings
import os
import numpy as np
from PIL import Image
import joblib

# Model paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'svm_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')
VGG_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'vgg16_features.h5')

def load_models():
    """Load SVM model and scaler"""
    try:
        svm_model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return svm_model, scaler
    except:
        return None, None

def extract_features_vgg16(image_path):
    """Extract features using VGG16"""
    try:
        from tensorflow.keras.applications import VGG16
        from tensorflow.keras.preprocessing.image import img_to_array
        from tensorflow.keras.applications.vgg16 import preprocess_input
        
        # Load VGG16 without top layer
        vgg16 = VGG16(weights='imagenet', include_top=False, pooling='avg')
        
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Extract features
        features = vgg16.predict(img_array, verbose=0)
        
        return features
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def index(request):
    """Home page with image classification form"""
    return render(request, 'klasifikasi/index.html')

@csrf_exempt
def classify(request):
    """Handle image classification request"""
    if request.method == 'POST':
        try:
            # Check if image file is uploaded
            if 'image' not in request.FILES:
                return JsonResponse({
                    'success': False,
                    'error': 'Tidak ada gambar yang diupload'
                })
            
            image_file = request.FILES['image']
            
            # Validate file type
            allowed_extensions = ['jpg', 'jpeg', 'png']
            file_extension = image_file.name.split('.')[-1].lower()
            
            if file_extension not in allowed_extensions:
                return JsonResponse({
                    'success': False,
                    'error': 'Format file tidak didukung. Gunakan JPG atau PNG'
                })
            
            # Save uploaded file temporarily
            temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp')
            os.makedirs(temp_dir, exist_ok=True)
            
            file_path = os.path.join(temp_dir, image_file.name)
            with default_storage.save(file_path, image_file):
                full_path = default_storage.path(file_path)
            
            # Extract features using VGG16
            features = extract_features_vgg16(full_path)
            
            if features is None:
                # Clean up temp file
                if os.path.exists(full_path):
                    os.remove(full_path)
                return JsonResponse({
                    'success': False,
                    'error': 'Gagal mengekstrak fitur dari gambar'
                })
            
            # Load models
            svm_model, scaler = load_models()
            
            if svm_model is None or scaler is None:
                # Clean up temp file
                if os.path.exists(full_path):
                    os.remove(full_path)
                return JsonResponse({
                    'success': False,
                    'error': 'Model belum dimuat. Silakan training model terlebih dahulu.'
                })
            
            # Scale features and predict
            features_scaled = scaler.transform(features)
            prediction = svm_model.predict(features_scaled)[0]
            
            # Get prediction probabilities if available
            try:
                probabilities = svm_model.predict_proba(features_scaled)[0]
                prob_dict = {
                    str(i): float(probabilities[i])
                    for i in range(len(probabilities))
                }
            except:
                prob_dict = {}
            
            # Map prediction to label
            label_map = {0: 'Normal', 1: 'Pneumonia', 2: 'COVID-19'}
            result = label_map.get(prediction, 'Unknown')
            
            # Clean up temp file
            if os.path.exists(full_path):
                os.remove(full_path)
            
            return JsonResponse({
                'success': True,
                'prediction': result,
                'prediction_code': int(prediction),
                'probabilities': prob_dict
            })
            
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': str(e)
            })
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})