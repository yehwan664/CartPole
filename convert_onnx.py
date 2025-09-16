# train_selfplay.py
import torch
import torch.nn as nn
from stable_baselines3 import PPO
import numpy as np
import os

# --- 설정 ---
MODEL_DIR = ""  # 모델이 저장된 폴더 경로
MODEL_FILENAME = "rl_model_160000_steps.zip"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

# 변환된 ONNX 모델을 저장할 경로와 파일명
# index.html 파일이 있는 루트 폴더에 저장해야 AI 모드가 인식할 수 있습니다.
ONNX_OUTPUT_PATH = "model.onnx"

# train.py에 정의된 환경의 관찰 공간 모양
# (배치 크기 1을 추가하여 [1, 20] 형태로 만들어야 합니다)
OBSERVATION_SHAPE = (1, 4) 

def convert_to_onnx():
    """
    Stable-Baselines3 PPO 모델(.zip)을 ONNX 형식으로 변환합니다.
    """
    print(f"'{MODEL_PATH}'에서 학습된 모델을 불러옵니다...")

    # 모델 파일이 존재하는지 확인
    if not os.path.exists(MODEL_PATH):
        print(f"오류: 모델 파일 '{MODEL_PATH}'을 찾을 수 없습니다.")
        print("먼저 train.py를 실행하여 모델을 학습시키고 저장해야 합니다.")
        return

    # Stable-Baselines3 모델 불러오기
    # PyTorch를 사용하도록 device='cpu'로 명시하는 것이 안정적입니다.
    try:
        model = PPO.load(MODEL_PATH, device='cpu')
    except Exception as e:
        print(f"모델을 불러오는 중 오류가 발생했습니다: {e}")
        return
        
    print("모델을 성공적으로 불러왔습니다.")

    # ONNX 변환을 위해 모델을 평가 모드(evaluation mode)로 설정합니다.
    # 이 과정은 드롭아웃(dropout)이나 배치 정규화(batch normalization) 등의
    # 학습용 레이어를 비활성화하여 일관된 출력을 보장합니다.
    model.policy.eval()

    # ONNX 변환을 위한 더미 입력 데이터를 생성합니다.
    # 이 데이터는 모델의 구조를 추적하는 데 사용되며, 실제 입력값은 중요하지 않습니다.
    dummy_input = torch.randn(OBSERVATION_SHAPE, dtype=torch.float32)

    print(f"모델을 ONNX 형식으로 변환합니다. 저장 위치: '{ONNX_OUTPUT_PATH}'")

    try:
        # torch.onnx.export 함수를 사용하여 모델을 변환합니다.
        torch.onnx.export(
            model.policy,                 # 변환할 모델의 정책 네트워크
            dummy_input,                  # 모델 구조 추적을 위한 더미 입력
            ONNX_OUTPUT_PATH,             # 저장될 ONNX 파일 경로
            opset_version=11,             # ONNX 버전 (11은 호환성이 좋음)
            input_names=['input'],        # ONNX 모델의 입력 레이어 이름
            output_names=['output'],      # ONNX 모델의 출력 레이어 이름
            dynamic_axes={'input': {0: 'batch_size'}, # 배치 크기가 변할 수 있도록 설정
                          'output': {0: 'batch_size'}}
        )
        print("-" * 50)
        print("✅ ONNX 변환이 성공적으로 완료되었습니다!")
        print(f"이제 'index.html' 파일을 브라우저에서 열고 'AI 모드'를 테스트할 수 있습니다.")
        print("-" * 50)

    except Exception as e:
        print(f"ONNX 변환 중 오류가 발생했습니다: {e}")

if __name__ == '__main__':
    convert_to_onnx()
