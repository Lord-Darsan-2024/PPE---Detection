#!/usr/bin/env python3
"""
Comprehensive system validation for PPE Detection System
Validates all critical components without Triton
"""

import logging
import sys
from pathlib import Path

import cv2
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)-8s | %(message)s'
)
logger = logging.getLogger(__name__)

def print_header(title: str) -> None:
    """Print section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def validate_model_loading() -> bool:
    """Validate ONNX model can be loaded"""
    print_header("PHASE 1: MODEL LOADING VALIDATION")
    
    try:
        from app.model import OnnxPPEClient
        
        # Test model resolution
        model_path = OnnxPPEClient._resolve_model_path()
        logger.info(f"✓ Model file found: {model_path}")
        logger.info(f"  Size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        # Test client initialization
        client = OnnxPPEClient.from_env()
        logger.info(f"✓ Client initialized successfully")
        logger.info(f"  Input size: {client.input_size}")
        logger.info(f"  Confidence threshold: {client.confidence_threshold}")
        logger.info(f"  NMS threshold: {client.nms_threshold}")
        
        # Test ONNX session loading
        client._ensure_session()
        logger.info(f"✓ ONNX session loaded successfully")
        logger.info(f"  Input tensor: {client._input_name}")
        logger.info(f"  Output tensor: {client._output_name}")
        
        return True
    except Exception as e:
        logger.error(f"✗ Model loading failed: {e}")
        return False

def validate_preprocessing() -> bool:
    """Validate image preprocessing pipeline"""
    print_header("PHASE 2: PREPROCESSING VALIDATION")
    
    try:
        from app.model import OnnxPPEClient
        
        client = OnnxPPEClient.from_env()
        client._ensure_session()
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        logger.info(f"✓ Created test image: {test_image.shape}")
        
        # Test preprocessing
        batch = client._preprocess(test_image)
        logger.info(f"✓ Preprocessing successful")
        logger.info(f"  Input shape: {test_image.shape}")
        logger.info(f"  Batch shape: {batch.shape}")
        logger.info(f"  Data type: {batch.dtype}")
        logger.info(f"  Value range: [{batch.min():.4f}, {batch.max():.4f}]")
        
        # Validate preprocessing correctness
        assert batch.shape[0] == 1, "Batch size should be 1"
        assert batch.shape[1] == 3, "Channels should be 3 (RGB)"
        assert batch.shape[2] == client.input_size, f"Height should be {client.input_size}"
        assert batch.shape[3] == client.input_size, f"Width should be {client.input_size}"
        assert batch.dtype == np.float32, "Output should be float32"
        assert batch.min() >= 0.0 and batch.max() <= 1.0, "Values should be normalized [0, 1]"
        
        logger.info(f"✓ Preprocessing validation passed")
        return True
    except Exception as e:
        logger.error(f"✗ Preprocessing validation failed: {e}")
        return False

def validate_inference() -> bool:
    """Validate inference pipeline"""
    print_header("PHASE 3: INFERENCE VALIDATION")
    
    try:
        import tempfile
        from app.model import OnnxPPEClient
        
        client = OnnxPPEClient.from_env()
        
        # Create synthetic test image in temp directory (Windows-compatible)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            test_image_path = tmp.name
        
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        cv2.imwrite(test_image_path, test_image)
        logger.info(f"✓ Created test image at {test_image_path}")
        
        # Run inference
        result = client.predict(test_image_path)
        logger.info(f"✓ Inference successful")
        logger.info(f"  Detections: {len(result.detections)}")
        logger.info(f"  Image shape: {result.image_shape}")
        
        # Clean up
        Path(test_image_path).unlink()
        
        return True
    except Exception as e:
        logger.error(f"✗ Inference validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def validate_cpu_compatibility() -> bool:
    """Validate CPU-only execution"""
    print_header("PHASE 4: CPU COMPATIBILITY VALIDATION")
    
    try:
        import onnxruntime as ort
        
        logger.info(f"✓ ONNX Runtime version: {ort.__version__}")
        logger.info(f"✓ Available providers: {ort.get_available_providers()}")
        
        # Check CPU provider is available
        if "CPUExecutionProvider" not in ort.get_available_providers():
            logger.error("✗ CPU provider not available")
            return False
        
        logger.info(f"✓ CPU provider is available")
        
        return True
    except Exception as e:
        logger.error(f"✗ CPU compatibility check failed: {e}")
        return False

def validate_api_endpoints() -> bool:
    """Validate API endpoints"""
    print_header("PHASE 5: API ENDPOINT VALIDATION")
    
    try:
        import requests
        
        # Test health endpoint
        response = requests.get("http://localhost:8000/health", timeout=5)
        assert response.status_code == 200, f"Health endpoint returned {response.status_code}"
        data = response.json()
        assert data["status"] == "healthy", "Health status should be 'healthy'"
        logger.info(f"✓ Health endpoint working")
        
        # Test root endpoint
        response = requests.get("http://localhost:8000/", timeout=5)
        assert response.status_code == 200, f"Root endpoint returned {response.status_code}"
        logger.info(f"✓ Root endpoint working")
        
        logger.info(f"✓ API endpoints validated")
        return True
    except Exception as e:
        logger.error(f"✗ API endpoint validation failed: {e}")
        return False

def validate_error_handling() -> bool:
    """Validate error handling"""
    print_header("PHASE 6: ERROR HANDLING VALIDATION")
    
    try:
        import requests
        
        # Test with invalid file
        response = requests.post(
            "http://localhost:8000/predict",
            files={"image": ("test.txt", b"invalid data", "text/plain")},
            timeout=5
        )
        assert response.status_code == 400, "Should reject non-image files"
        logger.info(f"✓ Invalid file type rejected (HTTP 400)")
        
        # Test with empty file
        response = requests.post(
            "http://localhost:8000/predict",
            files={"image": ("test.jpg", b"", "image/jpeg")},
            timeout=5
        )
        assert response.status_code == 400, "Should reject empty files"
        logger.info(f"✓ Empty file rejected (HTTP 400)")
        
        logger.info(f"✓ Error handling validated")
        return True
    except Exception as e:
        logger.error(f"✗ Error handling validation failed: {e}")
        return False

def main():
    """Run all validations"""
    print_header("PPE DETECTION SYSTEM - COMPREHENSIVE VALIDATION")
    
    results = {
        "Model Loading": validate_model_loading(),
        "Preprocessing": validate_preprocessing(),
        "Inference": validate_inference(),
        "CPU Compatibility": validate_cpu_compatibility(),
        "API Endpoints": validate_api_endpoints(),
        "Error Handling": validate_error_handling(),
    }
    
    # Print summary
    print_header("VALIDATION SUMMARY")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, passed_flag in results.items():
        status = "✓ PASS" if passed_flag else "✗ FAIL"
        print(f"  {status:8s} | {test_name}")
    
    print(f"\n  Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL VALIDATION TESTS PASSED - SYSTEM IS READY FOR DEPLOYMENT")
        return 0
    else:
        print(f"\n❌ {total - passed} tests failed - Please review errors above")
        return 1

if __name__ == "__main__":
    sys.exit(main())
