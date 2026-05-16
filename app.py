import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

st.set_page_config(
    page_title="Lungenkrebs KI-Demo",
    page_icon="🫁",
    layout="centered"
)

# Schönes Design
st.markdown("""
<style>
    .main {background-color: #f8f9fa;}
    h1 {color: #1e3a8a;}
</style>
""", unsafe_allow_html=True)

st.title("🫁 Lungenkrebs-Erkennung mit KI")
st.markdown("**Deep-Learning-Modell (Transfer Learning)** – Chest X-Ray Analyse")

st.info("⚠️ **Wichtig**: Dies ist eine Demo zu Bildungszwecken und ersetzt **keine** ärztliche Diagnose!")

# Modell laden (wird nur einmal geladen)
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('model.h5')   # <- hier deinen Modell-Namen anpassen, falls anders
        return model
    except Exception as e:
        st.error("❌ Modell konnte nicht geladen werden. Bitte `model.h5` ins Repository legen.")
        return None

model = load_model()

uploaded_file = st.file_uploader(
    "Röntgen- oder CT-Bild hochladen (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and model is not None:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Hochgeladenes Bild", use_column_width=True)
    
    # Preprocessing (an dein Modell anpassen – meist 224x224)
    with st.spinner("KI analysiert das Bild..."):
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        prediction = model.predict(img_array, verbose=0)
        
        # Annahme: binäre Klassifikation mit Sigmoid (0 = kein Krebs, 1 = Krebs)
        probability = float(prediction[0][0]) if len(prediction[0]) == 1 else float(prediction[0][1])
    
    with col2:
        st.subheader("Ergebnis")
        if probability > 0.5:
            st.error(f"**Hohe Wahrscheinlichkeit für Lungenkrebs** ({probability:.1%})")
        else:
            st.success(f"**Niedrige Wahrscheinlichkeit** ({probability:.1%})")
        
        st.progress(probability)
        st.metric("Konfidenz", f"{probability:.1%}")

st.markdown("---")
st.caption("Projekt basierend auf deinem `lung-cancer-detection`-Repo | Gebaut mit Streamlit + TensorFlow")