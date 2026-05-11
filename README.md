AgroScan 🌱
AI-Based Plant Disease Detection System
AgroScan is a Deep Learning-based web application designed to detect and classify plant diseases using leaf images. The system uses a custom 5-layer Convolutional Neural Network (CNN) trained on 38 different plant disease classes to provide real-time disease recognition with high accuracy.
Developed as a Semester End Project at Shifa Tameer-e-Millat University (STMU PRC).

Overview
AgroScan is a deep learning based plant disease detection system that classifies plant leaf diseases using images.
It is built using a custom Convolutional Neural Network (CNN) trained on 38 plant disease categories.
The system provides fast and accurate predictions through a simple web interface.

Developed as a semester project at Shifa Tameer-e-Millat University (STMU PRC).

Features
* Detects 38 plant disease classes
* Custom 5-layer CNN model
* Real-time prediction (~1.5 seconds)
* Image upload for disease detection
* Streamlit web interface
* High accuracy model performance

Technologies Used
* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Streamlit

Dataset
Dataset used: New Plant Diseases Dataset (Augmented)
[https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

Includes:
* 87,000+ images
* Healthy and diseased leaves
* 38 classes

Model Architecture
* 5 Convolutional layers
* Filters: 32 → 64 → 128 → 256 → 512
* MaxPooling layers
* Dropout (0.4)
* Dense layer (1500 neurons)
* Softmax output (38 classes)

Training:
* Optimizer: Adam
* Learning rate: 0.0001
* Epochs: 13

How It Works
1. Upload plant leaf image
2. Image preprocessing (resize + normalization)
3. CNN model predicts disease
4. Result displayed in real time

Installation
Clone repository:
bash id="i1"
git clone https://github.com/Sajidkhan100/agroscan.git
cd agroscan

Install dependencies:
bash id="i2"
pip install -r requirements.txt


Run application:
bash id="i3"
streamlit run app.py

Project Structure

```bash id="i4"
AgroScan/
│
├── model/
├── dataset/
├── app.py
├── train_model.py
├── requirements.txt
└── README.md

Results
* Accuracy: 95%+
* Fast prediction (~1.5s)
* Strong generalization across classes

Future Improvements
* Mobile app version
* Fertilizer recommendation system
* Cloud deployment
* Multilingual support

Developer
Sajid Khan

University
Department of Artificial Intelligence
Shifa Tameer-e-Millat University (STMU PRC)

