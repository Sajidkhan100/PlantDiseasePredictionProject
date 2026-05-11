import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


#Tensorflow model prediction
#python -m streamlit run main.py

def model_prediction(test_image):
    # Load the model
    model = tf.keras.models.load_model("modelfinalnewfinal128_model.keras")

    # If the uploaded file is from Streamlit, open with PIL
    from PIL import Image
    image = Image.open(test_image)
    image = image.resize((128, 128))

    # Convert to array and add batch dimension
    input_arr = np.array(image)
    input_arr = np.expand_dims(input_arr, axis=0)

    # Run prediction
    prediction = model.predict(input_arr)
    result_index = np.argmax(prediction)

    return result_index


#sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About", "Disease Recognition"])


#----------------------extra-----------------------------------
# Show pages
if app_mode == "Home":
    st.write("WELCOME TO PLANT DISEASE RECOGNITION SYSTEM")
    image_path = "home_page.png"
    st.image(image_path, width=700)
    st.markdown("""
        Welcome to the Plant Disease Recognition System! 🌿🔍

        Our mission is to help in identifying plant diseases efficiently. Upload an image of a plant, and our system will analyze it to detect any signs of diseases. Together, let's protect our crops and ensure a healthier harvest!

        ### How It Works
        1. **Upload Image:** Go to the **Disease Recognition** page and upload an image of a plant with suspected diseases.
        2. **Analysis:** Our system will process the image using advanced algorithms to identify potential diseases.
        3. **Results:** View the results and recommendations for further action.

        ### Why Choose Us?
        - **Accuracy:** Our system utilizes state-of-the-art machine learning techniques for accurate disease detection.
        - **User-Friendly:** Simple and intuitive interface for seamless user experience.
        - **Fast and Efficient:** Receive results in seconds, allowing for quick decision-making.

        ### Get Started
        Click on the **Disease Recognition** page in the sidebar to upload an image and experience the power of our Plant Disease Recognition System!

        ### About Us
        Learn more about the project, our team, and our goals on the **About** page.
    """)


elif app_mode == "About":
    st.header("This project predicts plant diseases using a trained TensorFlow model.")
    st.markdown("""
        # Dataset content table 
    st.subheader("Dataset Content")
    st.write(
    | Set   | Number of Images |
    |-------|-----------------|
    | Train | 70,295          |
    | Valid | 17,572          |
    | Test  | 33              |
    """)
    st.subheader("Illustration")
    image_path = "new.png"
    st.image(image_path, width=500)

    st.subheader("Contact Us")
    st.write("""
        **Email:** sssajidkhan999@gmail.com  
        **Contact:** +92 336 9175464  
        **WhatsApp:** +92 318 5837658  
        **Instagram:** sajjjiid_khann
        """)


# ---------------------- Disease Recognition ----------------------
if app_mode == "Disease Recognition":
    st.header("Disease Recognition")

    # Upload Image
    test_image = st.file_uploader("Choose an Image:", type=["jpg", "jpeg", "png"])

    if test_image is not None:
        if st.button("Show Image"):
            st.image(test_image, width=700)

    # ---------------------- Dictionaries ----------------------
    disease_info = {
        'Apple___Apple_scab': """Apple scab is caused by the fungus Venturia inaequalis.
It produces dark, scabby lesions on leaves and fruit.
Infected leaves may drop early, reducing photosynthesis.
Fruit can become misshapen and unmarketable.
Humidity and wet conditions promote disease spread.
Early detection and care are crucial.""",
        'Apple___Black_rot': """Black rot affects apple trees causing leaf spots, cankers, and fruit rot.
The disease weakens branches and reduces fruit quality.
It spreads via infected plant material and wet weather.
Pruning and proper sanitation help control it.
Fungicide application may be needed for severe cases.""",
        'Apple___Cedar_apple_rust': """This fungal disease affects apples and nearby cedar trees.
It produces yellow-orange spots on leaves and fruit.
Severe infections reduce photosynthesis and fruit quality.
Removing nearby cedars or applying fungicides helps control spread.
Monitor in spring during wet periods.""",
        'Apple___healthy': """This apple plant appears healthy with no visible signs of disease.
Regular monitoring and good farming practices help maintain health.
Ensure proper watering, nutrition, and pruning.
Keep an eye for any early symptoms of fungal infections.
Healthy plants produce better fruit.""",
        'Blueberry___healthy': """This blueberry plant appears healthy.
Monitor for any changes in leaf color or spots.
Provide sufficient sunlight and water.
Maintain soil pH suitable for blueberries.
Prune regularly for better growth.""",
        'Cherry_(including_sour)___Powdery_mildew': """Powdery mildew causes white powdery patches on leaves and stems.
It reduces photosynthesis and weakens the plant.
Spread is encouraged by warm and dry conditions.
Remove infected parts and ensure good airflow.
Fungicides may be needed for severe cases.""",
        'Cherry_(including_sour)___healthy': """This cherry plant appears healthy.
Maintain proper sunlight, water, and soil nutrients.
Keep foliage dry to prevent fungal diseases.
Inspect leaves regularly for early disease signs.
Healthy cherries produce better fruit quality.""",
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': """Cercospora leaf spot produces grayish lesions on leaves.
Leaves may yellow and die early, affecting yield.
Fungus spreads via spores in wet conditions.
Remove crop debris and rotate crops to prevent infection.
Fungicide treatment may be required for heavy infestations.""",
        'Corn_(maize)___Common_rust_': """Common rust produces reddish-brown pustules on leaves.
Severe infection reduces photosynthesis and plant growth.
Fungus spreads easily in wet weather.
Monitor regularly and remove infected leaves if possible.
Fungicide may be applied during high-risk periods.""",
        'Corn_(maize)___Northern_Leaf_Blight': """Northern leaf blight produces long gray-green lesions on leaves.
It can cause significant yield loss in corn.
Disease thrives in humid conditions with moderate temperatures.
Use resistant varieties and crop rotation to control spread.
Fungicide application is recommended for severe cases.""",
        'Corn_(maize)___healthy': """This corn plant appears healthy.
Ensure proper watering and nutrient supply.
Monitor for early signs of leaf spots or rust.
Rotate crops and remove debris to prevent diseases.
Healthy plants produce higher yields.""",
        'Grape___Black_rot': """Black rot affects leaves, stems, and fruit of grape plants.
It produces dark spots and cankers leading to fruit loss.
Disease spreads in wet weather via spores.
Prune infected parts and apply fungicides as needed.
Maintain good air circulation in vineyards.""",
        'Grape___Esca_(Black_Measles)': """Esca is a fungal disease causing black spots on grape leaves.
It weakens vines and reduces fruit quality.
Fungal spores spread through pruning tools or infected wood.
Remove infected vines and disinfect tools regularly.
Fungicides may help in prevention but not cure.""",
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': """Leaf blight causes brown lesions on grape leaves.
Severe infection reduces photosynthesis.
Fungus spreads easily in humid conditions.
Remove infected leaves and apply preventive fungicides.
Proper spacing and pruning improve airflow and reduce risk.""",
        'Grape___healthy': """This grape plant appears healthy.
Ensure proper pruning, watering, and nutrition.
Inspect regularly for early signs of disease.
Maintain good air circulation in vineyards.
Healthy vines produce quality grapes.""",
        'Orange___Haunglongbing_(Citrus_greening)': """Also known as citrus greening, it causes yellowing leaves and misshaped fruit.
Spread by insect vectors, it reduces fruit quality and yield.
Early detection is crucial to prevent spread.
Remove infected trees and control insect vectors.
Use certified disease-free planting material.""",
        'Peach___Bacterial_spot': """Bacterial spot causes dark lesions on leaves and fruit of peach trees.
Leaves may drop prematurely and reduce photosynthesis.
Spread is favored by warm and wet conditions.
Prune infected parts and apply copper-based sprays.
Monitor regularly for early signs.""",
        'Peach___healthy': """This peach plant appears healthy.
Maintain proper watering, fertilization, and pruning.
Inspect for pests or diseases regularly.
Healthy trees produce higher-quality fruit.
Keep soil well-drained and avoid waterlogging.""",
        'Pepper,_bell___Bacterial_spot': """Bacterial spot produces dark lesions on pepper leaves and fruit.
Infected leaves may drop early, reducing yield.
Spread occurs via water splashes and contaminated tools.
Remove infected parts and apply copper-based sprays.
Avoid overhead watering to reduce spread.""",
        'Pepper,_bell___healthy': """This pepper plant appears healthy.
Ensure proper watering, nutrition, and sunlight.
Monitor for early signs of leaf spots or rot.
Keep plants well spaced for airflow.
Healthy plants produce better fruits.""",
        'Potato___Early_blight': """Early blight produces dark spots on leaves and stems of potatoes.
It reduces photosynthesis and may affect yield.
Fungus spreads in wet and humid conditions.
Remove infected leaves and apply fungicides if needed.
Practice crop rotation to reduce recurrence.""",
        'Potato___Late_blight': """Late blight causes dark lesions on leaves and stems.
It spreads rapidly in wet and cool conditions.
Can destroy entire crops if uncontrolled.
Use resistant varieties and remove infected plants.
Apply recommended fungicides promptly.""",
        'Potato___healthy': """This potato plant appears healthy.
Monitor leaves regularly for any spots or discoloration.
Ensure proper watering and nutrient supply.
Practice crop rotation to prevent fungal diseases.
Healthy plants yield better potatoes.""",
        'Raspberry___healthy': """This raspberry plant appears healthy.
Maintain proper watering and nutrition.
Inspect for pests or disease signs regularly.
Prune old or infected canes for better airflow.
Healthy plants produce quality berries.""",
        'Soybean___healthy': """This soybean plant appears healthy.
Ensure sufficient sunlight, water, and nutrients.
Monitor for leaf spots or fungal infections.
Keep rows spaced to improve airflow.
Healthy plants produce higher yield.""",
        'Squash___Powdery_mildew': """Powdery mildew produces white powdery spots on squash leaves.
It reduces photosynthesis and weakens plants.
Fungus spreads in warm, dry conditions.
Remove infected leaves and apply fungicides if needed.
Maintain good airflow around plants.""",
        'Strawberry___Leaf_scorch': """Leaf scorch causes reddish-brown spots on strawberry leaves.
Leaves may die prematurely reducing photosynthesis.
Fungal disease spreads in humid conditions.
Remove infected leaves and apply recommended fungicides.
Ensure proper spacing and ventilation.""",
        'Strawberry___healthy': """This strawberry plant appears healthy.
Maintain proper watering, sunlight, and nutrition.
Inspect leaves regularly for spots or pests.
Remove old leaves to improve airflow.
Healthy plants produce better berries.""",
        'Tomato___Bacterial_spot': """Bacterial spot causes dark lesions on tomato leaves and fruits.
Leaves may drop reducing yield.
Spread by splashing water or contaminated tools.
Remove infected parts and apply copper sprays.
Ensure plants have good airflow and spacing.""",
        'Tomato___Early_blight': """Early blight causes dark spots on leaves and stems.
Reduces photosynthesis and affects fruit quality.
Fungal disease spreads in humid conditions.
Remove infected leaves and apply fungicides if needed.
Use crop rotation to reduce recurrence.""",
        'Tomato___Late_blight': """Late blight causes large dark lesions on leaves and fruit.
Spreads rapidly in cool and wet conditions.
Can destroy entire crops if uncontrolled.
Remove infected plants and apply recommended fungicides.
Plant resistant varieties when possible.""",
        'Tomato___Leaf_Mold': """Leaf mold produces yellow spots on tomato leaves.
Thrives in high humidity.
Reduces photosynthesis and fruit yield.
Remove affected leaves and improve ventilation.
Use fungicides if necessary.""",
        'Tomato___Septoria_leaf_spot': """Septoria leaf spot causes small dark spots on tomato leaves.
Severely infected leaves may drop prematurely.
Spread through water splashes and contaminated tools.
Remove infected leaves and apply fungicides.
Maintain good spacing and airflow.""",
        'Tomato___Spider_mites Two-spotted_spider_mite': """Spider mites cause yellowing and tiny spots on tomato leaves.
Infestation reduces photosynthesis and growth.
Spread rapidly in hot and dry conditions.
Use insecticidal soaps or miticides if needed.
Maintain plant health and monitor regularly.""",
        'Tomato___Target_Spot': """Target spot produces brown lesions with concentric rings on leaves.
Severely infected leaves may drop reducing yield.
Spread by water splashes and humid conditions.
Remove infected leaves and apply fungicides.
Maintain proper spacing and airflow.""",
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus': """TYLCV causes yellowing and curling of tomato leaves.
Transmitted by whiteflies.
Reduces photosynthesis and fruit yield.
Remove infected plants and control whitefly population.
Use resistant varieties if available.""",
        'Tomato___Tomato_mosaic_virus': """Tomato mosaic virus causes mottled leaves and stunted growth.
Spread via contaminated tools or seeds.
Reduce spread by disinfecting tools and using clean seeds.
Remove infected plants if severely affected.
Maintain hygiene and monitor regularly.""",
        'Tomato___healthy': """This tomato plant appears healthy.
Provide proper sunlight, water, and nutrients.
Monitor for early signs of diseases and pests.
Maintain good plant spacing and airflow.
Healthy plants produce high-quality fruits."""
    }

    disease_treatments = {
        'Apple___Apple_scab': "Remove infected leaves, apply recommended fungicides, maintain air circulation, avoid wetting foliage.",
        'Apple___Black_rot': "Prune infected branches, remove fallen debris, apply fungicides during growing season, improve air flow.",
        'Apple___Cedar_apple_rust': "Remove nearby cedar trees, apply protective fungicides in spring, monitor yellow-orange spots.",
        'Apple___healthy': "No treatment needed. Maintain regular care, watering, and nutrient supply.",
        'Blueberry___healthy': "No treatment needed. Maintain proper care, water, and nutrients.",
        'Cherry_(including_sour)___Powdery_mildew': "Remove infected leaves, apply fungicides, ensure good airflow.",
        'Cherry_(including_sour)___healthy': "No treatment needed. Regular care and monitoring.",
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': "Remove infected leaves, apply fungicide, rotate crops.",
        'Corn_(maize)___Common_rust_': "Apply fungicide, remove severely infected leaves, ensure good airflow.",
        'Corn_(maize)___Northern_Leaf_Blight': "Use resistant varieties, apply fungicides, rotate crops.",
        'Corn_(maize)___healthy': "No treatment needed. Maintain proper care.",
        'Grape___Black_rot': "Prune infected parts, apply fungicides, maintain airflow.",
        'Grape___Esca_(Black_Measles)': "Remove infected vines, disinfect tools, consider fungicides.",
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': "Remove infected leaves, apply fungicides, improve spacing.",
        'Grape___healthy': "No treatment needed. Maintain good care and airflow.",
        'Orange___Haunglongbing_(Citrus_greening)': "Remove infected trees, control insect vectors, use disease-free seedlings.",
        'Peach___Bacterial_spot': "Prune infected parts, apply copper sprays, monitor regularly.",
        'Peach___healthy': "No treatment needed. Maintain care and nutrients.",
        'Pepper,_bell___Bacterial_spot': "Remove infected parts, apply copper sprays, avoid overhead watering.",
        'Pepper,_bell___healthy': "No treatment needed. Maintain care and spacing.",
        'Potato___Early_blight': "Remove infected leaves, apply fungicides, rotate crops.",
        'Potato___Late_blight': "Remove infected plants, apply fungicides, use resistant varieties.",
        'Potato___healthy': "No treatment needed. Maintain care and monitor.",
        'Raspberry___healthy': "No treatment needed. Maintain care and pruning.",
        'Soybean___healthy': "No treatment needed. Maintain care and spacing.",
        'Squash___Powdery_mildew': "Remove infected leaves, apply fungicides, improve airflow.",
        'Strawberry___Leaf_scorch': "Remove infected leaves, apply fungicides, maintain spacing.",
        'Strawberry___healthy': "No treatment needed. Maintain care and spacing.",
        'Tomato___Bacterial_spot': "Remove infected parts, apply copper sprays, ensure airflow.",
        'Tomato___Early_blight': "Remove infected leaves, apply fungicides, rotate crops.",
        'Tomato___Late_blight': "Remove infected plants, apply fungicides, use resistant varieties.",
        'Tomato___Leaf_Mold': "Remove affected leaves, improve ventilation, use fungicides if necessary.",
        'Tomato___Septoria_leaf_spot': "Remove infected leaves, apply fungicides, maintain spacing.",
        'Tomato___Spider_mites Two-spotted_spider_mite': "Use insecticidal soaps or miticides, maintain plant health.",
        'Tomato___Target_Spot': "Remove infected leaves, apply fungicides, maintain airflow.",
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus': "Remove infected plants, control whiteflies, use resistant varieties.",
        'Tomato___Tomato_mosaic_virus': "Disinfect tools, remove infected plants, maintain hygiene.",
        'Tomato___healthy': "No treatment needed. Maintain care, water, and spacing."
    }

    # ---------------------- Session State for Prediction ----------------------
    if "result_index" not in st.session_state:
        st.session_state.result_index = None

    # ---------------------- Predict Button ----------------------
    if st.button("Predict") and test_image is not None:
        with st.spinner("Please Wait.."):
            st.session_state.result_index = model_prediction(test_image)

            class_name = [
                'Apple___Apple_scab',
                'Apple___Black_rot',
                'Apple___Cedar_apple_rust',
                'Apple___healthy',
                'Blueberry___healthy',
                'Cherry_(including_sour)___Powdery_mildew',
                'Cherry_(including_sour)___healthy',
                'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
                'Corn_(maize)___Common_rust_',
                'Corn_(maize)___Northern_Leaf_Blight',
                'Corn_(maize)___healthy',
                'Grape___Black_rot',
                'Grape___Esca_(Black_Measles)',
                'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
                'Grape___healthy',
                'Orange___Haunglongbing_(Citrus_greening)',
                'Peach___Bacterial_spot',
                'Peach___healthy',
                'Pepper,_bell___Bacterial_spot',
                'Pepper,_bell___healthy',
                'Potato___Early_blight',
                'Potato___Late_blight',
                'Potato___healthy',
                'Raspberry___healthy',
                'Soybean___healthy',
                'Squash___Powdery_mildew',
                'Strawberry___Leaf_scorch',
                'Strawberry___healthy',
                'Tomato___Bacterial_spot',
                'Tomato___Early_blight',
                'Tomato___Late_blight',
                'Tomato___Leaf_Mold',
                'Tomato___Septoria_leaf_spot',
                'Tomato___Spider_mites Two-spotted_spider_mite',
                'Tomato___Target_Spot',
                'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
                'Tomato___Tomato_mosaic_virus',
                'Tomato___healthy'
            ]

            st.success("Model is Predicting it's a {}".format(
                class_name[st.session_state.result_index]
            ))

    # ---------------------- Show Description & Treatment ----------------------
    if st.session_state.result_index is not None:
        class_name = [
            'Apple___Apple_scab',
            'Apple___Black_rot',
            'Apple___Cedar_apple_rust',
            'Apple___healthy',
            'Blueberry___healthy',
            'Cherry_(including_sour)___Powdery_mildew',
            'Cherry_(including_sour)___healthy',
            'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
            'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight',
            'Corn_(maize)___healthy',
            'Grape___Black_rot',
            'Grape___Esca_(Black_Measles)',
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
            'Grape___healthy',
            'Orange___Haunglongbing_(Citrus_greening)',
            'Peach___Bacterial_spot',
            'Peach___healthy',
            'Pepper,_bell___Bacterial_spot',
            'Pepper,_bell___healthy',
            'Potato___Early_blight',
            'Potato___Late_blight',
            'Potato___healthy',
            'Raspberry___healthy',
            'Soybean___healthy',
            'Squash___Powdery_mildew',
            'Strawberry___Leaf_scorch',
            'Strawberry___healthy',
            'Tomato___Bacterial_spot',
            'Tomato___Early_blight',
            'Tomato___Late_blight',
            'Tomato___Leaf_Mold',
            'Tomato___Septoria_leaf_spot',
            'Tomato___Spider_mites Two-spotted_spider_mite',
            'Tomato___Target_Spot',
            'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
            'Tomato___Tomato_mosaic_virus',
            'Tomato___healthy'
        ]

        if st.button("Show Disease Description"):
            st.write(disease_info[class_name[st.session_state.result_index]])

        if st.button("Show Treatment"):
            st.write(disease_treatments[class_name[st.session_state.result_index]])









