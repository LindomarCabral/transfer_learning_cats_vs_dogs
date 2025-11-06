# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
import sys
import os

# ========== CONFIGURAÇÃO INICIAL ==========
# Tenta encontrar o modelo em vários locais possíveis
def encontrar_modelo():
    possiveis_caminhos = [
        'cats_vs_dogs_model.keras',
        'src/cats_vs_dogs_model.keras',
        '../cats_vs_dogs_model.keras',
        'cats_vs_dogs_model.h5',
        'src/cats_vs_dogs_model.h5',
        '../cats_vs_dogs_model.h5'
    ]
    
    for caminho in possiveis_caminhos:
        if os.path.exists(caminho):
            return caminho
    
    return None

CAMINHO_DO_MODELO = encontrar_modelo()

if CAMINHO_DO_MODELO is None:
    print("❌ Erro: Arquivo do modelo não encontrado!")
    print("Procurei em:")
    print("- cats_vs_dogs_model.keras")
    print("- src/cats_vs_dogs_model.keras") 
    print("- ../cats_vs_dogs_model.keras")
    print("- cats_vs_dogs_model.h5")
    print("- src/cats_vs_dogs_model.h5")
    print("- ../cats_vs_dogs_model.h5")
    sys.exit(1)

print(f"✅ Modelo encontrado em: {CAMINHO_DO_MODELO}")

# Define o caminho para a imagem
if len(sys.argv) > 1:
    CAMINHO_DA_IMAGEM_TESTE = sys.argv[1]
    # Ajusta caminho relativo se necessário
    if not os.path.exists(CAMINHO_DA_IMAGEM_TESTE):
        CAMINHO_DA_IMAGEM_TESTE = f"../{CAMINHO_DA_IMAGEM_TESTE}"
else:
    print("❌ Erro: Forneça o caminho da imagem como argumento")
    print("Exemplo: python3 src/preditor.py images/foto1.jpeg")
    sys.exit(1)

TAMANHO_IMAGEM = (160, 160) 

print(f"TensorFlow version: {tf.__version__}")

# --- FUNÇÃO PARA DEFINIR A ARQUITETURA ---
def build_my_model():
    base_model = MobileNetV2(
        input_shape=(TAMANHO_IMAGEM[0], TAMANHO_IMAGEM[1], 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = True

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

# --- FUNÇÃO PARA PREPARAR IMAGEM ---
def preparar_imagem(caminho_da_nova_imagem, tamanho_esperado):
    try:
        if not os.path.exists(caminho_da_nova_imagem):
            print(f"❌ Arquivo não encontrado: {caminho_da_nova_imagem}")
            sys.exit(1)
            
        img = image.load_img(caminho_da_nova_imagem, target_size=tamanho_esperado)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array / 255.0 
    except Exception as e:
        print(f"❌ Erro ao processar a imagem: {e}")
        sys.exit(1)

# --- CARREGAR MODELO ---
try:
    model = build_my_model() 
    model.load_weights(CAMINHO_DO_MODELO) 
    print(f"✅ Modelo carregado com sucesso!")
except Exception as e:
    print(f"❌ Erro ao carregar modelo: {e}")
    sys.exit(1)

# --- FAZER PREDIÇÃO ---
print(f"⏳ Processando: {CAMINHO_DA_IMAGEM_TESTE}")
imagem_pronta = preparar_imagem(CAMINHO_DA_IMAGEM_TESTE, TAMANHO_IMAGEM)

print("🧠 Fazendo predição...")
predicoes = model.predict(imagem_pronta)
probabilidade_cao = predicoes[0][0]

# --- MOSTRAR RESULTADO ---
if probabilidade_cao > 0.5:
    classe_prevista = "Cachorro (Dog)"
    confianca = probabilidade_cao
else:
    classe_prevista = "Gato (Cat)"
    confianca = 1 - probabilidade_cao

print("\n=== RESULTADO ===")
print(f"Imagem: {os.path.basename(CAMINHO_DA_IMAGEM_TESTE)}")
print(f"Previsão: {classe_prevista}")
print(f"Confiança: {confianca * 100:.2f}%")
print("=================")