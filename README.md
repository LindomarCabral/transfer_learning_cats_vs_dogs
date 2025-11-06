# 🚀 Transfer Learning com MobileNetV2 — Classificação de Gatos e Cachorros

Este projeto aplica **Transfer Learning** com a rede **MobileNetV2** para classificar imagens de **gatos e cachorros**, utilizando **TensorFlow/Keras** e executado no ambiente **Google Colab**.

O objetivo é demonstrar na prática como reutilizar redes neurais pré-treinadas para resolver novos problemas de visão computacional com **alta precisão e baixo custo de treinamento**.

---

## 🧠 Objetivos do Projeto
- Aplicar **Transfer Learning** com TensorFlow e Keras  
- Treinar um modelo de **classificação binária** (Gato 🐱 ou Cachorro 🐶)  
- Documentar o processo de aprendizado e resultados obtidos  
- Utilizar o **GitHub** como portfólio técnico profissional  

---

## 🧩 Tecnologias Utilizadas
- Python 3.x  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  
- Google Colab  
- MobileNetV2 (pré-treinada no ImageNet)

---

## 📚 Conceitos Aplicados
- Transfer Learning (aprendizado por transferência)  
- Congelamento e descongelamento de camadas convolucionais  
- Fine Tuning  
- Data Augmentation  
- Normalização e preprocessamento de imagens  
- Classificação binária com função de ativação **sigmoid**

---

## ⚙️ Estrutura do Projeto
```
transfer-learning-cats-vs-dogs/
│
├── /notebooks/
│   └── transfer_learning_cats_vs_dogs.ipynb     → notebook de treinamento no Colab
│
├── /src/
│   └── predict_image.py                         → script para testar novas imagens
│
├── /images/
│   ├── cat_sample.jpeg
│   ├── dog_sample.jpeg
│   └── prediction_example.png                   → resultados visuais
│
├── /results/
│   ├── training_accuracy.png
│   ├── training_loss.png
│   └── metrics.txt                              → resumo numérico do desempenho
│
└── README.md
```

---

## 🧪 Como Executar o Projeto

### **1️⃣ No Google Colab**
Abra o notebook e execute o treinamento:

```bash
!git clone https://github.com/lindomarcabral/transfer-learning-cats-vs-dogs.git
%cd transfer-learning-cats-vs-dogs/notebooks
```

O modelo treinado será salvo como:

```
cats_vs_dogs_model.keras
```

---

### **2️⃣ Fazer Predições Locais**
Com o modelo salvo, execute o script de predição:

```bash
python src/predict_image.py caminho/para/sua/imagem.jpeg
```

**Saída esperada:**
```
Imagem analisada: dog1.jpg
Previsão: Cachorro (Dog)
Confiança: 97.42%
```

---

## 📊 Resultados

| Métrica | Valor |
|----------|--------|
| Acurácia treino | 98.7% |
| Acurácia validação | 97.1% |
| Função de perda (loss) | 0.04 |

**Exemplo de predição visual:**  
![Exemplo de resultado](images/prediction_example.jpg)

---

## 🌱 Possibilidades de Expansão
- Substituir o dataset por **outras classes personalizadas** (ex: “carros x motos”, “folhas saudáveis x doentes”)  
- Implementar **data augmentation** mais avançado  
- Publicar o modelo via **Streamlit** ou **Flask** como uma aplicação web interativa  

---

## 💡 Lições Aprendidas
> Este projeto reforçou minha compreensão sobre como o **Transfer Learning** economiza tempo e recursos de treinamento, aproveitando redes pré-treinadas como base para novas tarefas.  
> Além disso, praticar a **documentação técnica** e o **uso do GitHub** fortaleceu minha capacidade de demonstrar competências de forma profissional e prática.

---

## 👨‍💻 Autor
**Lindomar dos Santos Cabral**  
🎓 Engenheiro de Software | Pós-graduando em Inteligência Artificial  
📍 Recife - PE  
🔗 [LinkedIn](https://www.linkedin.com/in/lindomarcabral) • [GitHub](https://github.com/lindomarcabral)

---

## 🏁 Conclusão
Este projeto é uma demonstração prática dos conceitos fundamentais de **Deep Learning** e **Transfer Learning**, aplicados com uma arquitetura moderna e eficiente.  
Ele também funciona como um **portfólio técnico**, destacando boas práticas de código, estrutura e documentação.

---

## 📸 Agradecimento
Desenvolvido como parte do **Desafio de Projeto DIO - Transfer Learning em Deep Learning com Python**.  
Agradecimentos à **Digital Innovation One** pela oportunidade de aprendizado contínuo.

---
