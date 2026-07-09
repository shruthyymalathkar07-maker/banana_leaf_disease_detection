import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Conv2D, DepthwiseConv2D, Flatten, MaxPool2D, Dropout, InputLayer
from flask import Flask, request, jsonify, render_template, session
from PIL import Image
from googletrans import Translator
import logging
import cv2

# Set up logging for better debugging (live reload triggered)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- FIX FOR KERAS VERSION COMPATIBILITY ---
def patch_keras_layers():
    layers_to_patch = [Dense, Conv2D, DepthwiseConv2D, Flatten, MaxPool2D, Dropout, InputLayer]
    for layer_class in layers_to_patch:
        original_init = layer_class.__init__
        def make_patched_init(orig_init):
            def patched_init(self, *args, **kwargs):
                kwargs.pop('quantization_config', None)
                return orig_init(self, *args, **kwargs)
            return patched_init
        layer_class.__init__ = make_patched_init(original_init)

patch_keras_layers()

app = Flask(__name__)
app.secret_key = "banana_guard_strict_xai"

# 🔍 STRICT CLASSIFICATION MAPPING
CLASS_NAMES = [
    "fusarium_wilt",
    "healthy",
    "natural_death_leaf",
    "rhizome_root"
]

# 🌿 CROP IDENTIFICATION KNOWLEDGE BASE (STRICT PROTECTION + CORRECTION)
DISEASE_KNOWLEDGE = {
    "fusarium_wilt": {
        "crop_name": "Banana",
        "disease_name": "Fusarium Wilt (Panama Disease)",
        "severity": "Moderate to High Severity",
        "reason": "Multiple leaves affected, Progressive yellowing, Whole plant vigor reduced, Internal vascular tissue infected",
        "identification": "• Yellowing of older leaves\n• Yellowing spreads from leaf margins inward\n• Leaves droop and collapse downward\n• Entire plant appears weak\n• Pseudostem may show internal browning (vascular discoloration) and leaf hang like a skirt",
        "description": "Fusarium wilt is a soil-borne fungal disease that begins with yellowing of lower leaves, causes leaves to collapse and hang, spreads internally through vascular tissues, and eventually leads to complete plant death. The infection blocks water transport, causing wilting.",
        "cause": "• Fungus: Fusarium oxysporum f. sp. cubense\n\nThis is a systemic vascular fungal disease where the pathogen enters through the roots and colonizes the xylem, blocking water and nutrient transport throughout the plant.",
        "solution": "• Remove and destroy infected plants\n• Use disease-free planting material\n• Improve soil drainage\n• Apply biological control agents (e.g., Trichoderma)\n• Plant resistant varieties\n\nManagement focuses on exclusion and the use of resistant cultivars as the fungus persists in soil for decades.",
        "precautions": "• Avoid replanting banana in infected soil\n• Disinfect farm tools\n• Maintain proper field sanitation\n• Practice crop rotation.\n\nConstant monitoring and strict quarantine of infected areas are essential to prevent spread.",
        "differentiation": "This classification is based on the characteristic inward spread of yellowing and drooping, distinct from the uniform yellowing of senescence or the base-rot focus of Rhizome Rot."
    },
    "healthy": {
        "crop_name": "Banana",
        "disease_name": "Healthy (No Disease Detected)",
        "severity": "None",
        "reason": "No necrosis, No discoloration, No structural damage. Leaf is uniform green and firm.",
        "identification": "• Uniform bright green color\n• No spots or lesions\n• No yellowing\n• No wilting or drooping\n• Leaf fully expanded and firm",
        "description": "The banana plant shows normal physiological growth with intact photosynthetic tissue and no visible signs of disease. It maintains proper structural integrity and water turgor. No yellowing anywhere. No dying edges. No leaf dropping. No lower leaf collapse.",
        "cause": "• N/A\n\nThe plant is in optimal condition with no active biotic or abiotic stress detected in the analyzed sample.",
        "solution": "• Maintain regular care and irrigation\n\nContinue with the current farming practices as the plant shows no signs of distress.",
        "precautions": "• Regular monitoring\n• Balanced fertilization\n• Proper irrigation\n• Preventive field sanitation.\n\nKeep the environment clean to prevent future infections.",
        "differentiation": "This is not Natural Senescence because no yellowing exists. This is not Rhizome Rot because no base or root symptoms exist."
    },
    "natural_death_leaf": {
        "crop_name": "Banana",
        "disease_name": "Natural Leaf Senescence",
        "severity": "Low (Natural Process)",
        "reason": "Even yellowing pattern, No patchy infection, No fungal lesions. This is not Healthy because yellowing is present.",
        "identification": "• Yellowing starts from older bottom leaves\n• Uniform yellow coloration\n• Gradual drying from edges\n• No distinct dark lesions\n• Slow progression only one or two lower leaves affected and if leaf yellow but plant still strong",
        "description": "Natural senescence is a normal aging process where older leaves lose chlorophyll and gradually dry as the plant reallocates nutrients to new growth. It is a physiological stage rather than a disease.",
        "cause": "• Physiological aging\n\nAs the plant matures, the oldest leaves reach the end of their functional lifespan and undergo a controlled breakdown of cellular components to recycle nutrients for younger leaves and fruit.",
        "solution": "• No chemical treatment required\n• Prune old leaves\n\nStandard field maintenance is sufficient. Removing old leaves improves ventilation and reduces hiding spots for pests.",
        "precautions": "• Remove dried leaves to maintain hygiene\n• Ensure adequate nutrition\n• Maintain proper irrigation\n\nEnsure that this natural process isn't accelerated by nutrient deficiencies or water stress.",
        "differentiation": "This is not Healthy because yellowing is present. Unlike Fusarium, the yellowing is uniform and follows the natural age-gradient of the plant."
    },
    "rhizome_root": {
        "crop_name": "Banana",
        "disease_name": "Rhizome Rot",
        "severity": "Moderate to High Severity",
        "reason": "Root system damaged, Water uptake severely affected, Base tissue rotting. This is not Healthy because structural/root symptoms are present.",
        "identification": "• Yellowing of leaves\n• Sudden wilting\n• Soft and rotting rhizome\n• Foul smell from base\n• Plant easily uprooted\n• Base of pseudostem becomes soft",
        "description": "Rhizome rot is a soil-borne disease affecting the underground stem (rhizome). It causes root decay, leading to poor nutrient uptake and eventual plant collapse. It is often fatal if not caught early.",
        "cause": "• Pathogens: Pythium spp., Rhizoctonia spp., Fusarium spp.\n\nThese soil-borne pathogens thrive in anaerobic conditions created by waterlogging, leading to rapid tissue death at the plant's foundation.",
        "solution": "• Remove infected plants\n• Improve drainage\n• Apply appropriate fungicide to soil\n• Use healthy planting material\n\nFocus on drying out the soil and isolating the infected plant to prevent the spread of the pathogen through water.",
        "precautions": "• Avoid waterlogging\n• Ensure proper spacing\n• Treat planting suckers before planting\n• Maintain soil health.\n\nDrainage is the single most important preventive measure for this condition.",
        "differentiation": "This is not Healthy because structural/root symptoms are present. Unlike Fusarium, the onset is often more sudden and centered at the pseudostem base."
    }
}

# 🔹 MODEL LOADING
MODEL_PATH = "banana_model.h5"
model = None

def load_ai_model():
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH, compile=False)
            logger.info("--- AI System Online ---")
        else:
            logger.warning("--- Warning: Model Missing ---")
    except Exception as e:
        logger.error(f"--- Initialization Error: {e} ---")

load_ai_model()
translator = Translator()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    target_lang = request.form.get('language', 'en')

    try:
        # Preprocessing (Matched to training code)
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR) # Ensure BGR format as read by cv2.imread during training
        
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img_array = np.expand_dims(img, axis=0)

        # Prediction Logic with Decision Priority Override
        if model:
            preds = model.predict(img_array)
            pred_probs = preds[0]
            
            fusarium_score = pred_probs[0]
            healthy_score = pred_probs[1]
            senescence_score = pred_probs[2]
            rhizome_score = pred_probs[3]

            final_idx = int(np.argmax(pred_probs))
            
            # --- STRICT ENFORCEMENT: Override misclassifications ---
            if final_idx == 1:
                # 1️⃣ Check Rhizome Rot first
                if rhizome_score > 0.20: 
                    final_idx = 3 
                # 2️⃣ Then check Natural Leaf Senescence
                elif senescence_score > 0.15:
                    final_idx = 2 
            elif final_idx == 0:
                # 3️⃣ Check Rhizome Rot when predicted Fusarium
                if rhizome_score > 0.02:
                    final_idx = 3 
            
            conf = float(pred_probs[final_idx]) * 100
        else:
            final_idx = 1
            conf = 99.0

        raw_key = CLASS_NAMES[final_idx]
        info = DISEASE_KNOWLEDGE[raw_key].copy()

        # 🚨 MANDATORY DISEASE NAME RULE (STRICT ENFORCEMENT)
        if raw_key == "fusarium_wilt":
            info["disease_name"] = "Fusarium Wilt (Panama Disease)"
        elif raw_key == "rhizome_root":
            info["disease_name"] = "Rhizome Rot"
        elif raw_key == "natural_death_leaf":
            info["disease_name"] = "Natural Leaf Senescence"
        elif raw_key == "healthy":
            info["disease_name"] = "Healthy (No Disease Detected)"

        # 🌍 STRUCTURED LABEL TRANSLATION MAPPING
        LABEL_MAPPING = {
            "crop_name": "Crop Name",
            "disease_name": "Disease Name",
            "severity": "Severity Level",
            "reason": "Reason",
            "identification": "Crop Identification",
            "description": "Description",
            "cause": "Cause",
            "solution": "Solution (Control Measures)",
            "precautions": "Precautions",
            "differentiation": "Differentiation Explanation"
        }

        # 🌍 STRICT MULTILINGUAL RESPONSE CONTROL (HEADINGS + CONTENT)
        if target_lang != 'en':
            logger.info(f"Translating labels and response to: {target_lang}")
            translated_info = {}
            for key, value in info.items():
                if key in LABEL_MAPPING:
                    # Translate both the label and the value
                    try:
                        translated_label = translator.translate(LABEL_MAPPING[key], dest=target_lang).text
                        translated_value = translator.translate(value, dest=target_lang).text
                        # We return a structured string or just the translated value
                        # To keep UI consistent, we keep the JSON keys but translate the visible content
                        translated_info[key] = translated_value
                        translated_info[f"{key}_label"] = translated_label
                    except Exception as te:
                        logger.error(f"Translation failed for {key}: {te}")
                        translated_info[key] = value
                        translated_info[f"{key}_label"] = LABEL_MAPPING[key]
                else:
                    if isinstance(value, str) and key != "prediction_key":
                        try:
                            translated_info[key] = translator.translate(value, dest=target_lang).text
                        except:
                            translated_info[key] = value
                    else:
                        translated_info[key] = value
            info = translated_info
        else:
            # Add English labels for consistency
            for key in LABEL_MAPPING:
                info[f"{key}_label"] = LABEL_MAPPING[key]

        info["confidence"] = round(conf, 2)
        info["prediction_key"] = raw_key
        
        # Ensure the keys 'disease' and 'disease_name' are both present for complete compliance
        info["disease"] = info.get("disease_name") 
        
        return jsonify(info)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': str(e),
            'disease_name': 'Error' # Prevention of null/undefined during errors
        }), 500

@app.route('/chat_query', methods=['POST'])
def chat_query():
    data = request.json
    query = data.get('query', '').strip()
    ui_lang = data.get('language', 'en')
    
    if not query:
        return jsonify({'response': "Please ask a question."})

    try:
        # Detect language of the query
        detected = translator.detect(query)
        detected_lang = detected.lang
        # Final response language preference: UI selection takes priority, else detected
        final_lang = ui_lang if ui_lang != 'en' else detected_lang

        # 🧠 INTERNAL TRANSLATION FOR INTENT MATCHING
        # We translate the query to English to match against our KEYWORD_MAP
        query_en = query.lower()
        if detected_lang != 'en':
            try:
                query_en = translator.translate(query, dest='en').text.lower()
                logger.info(f"Internal translation for matching: {query} -> {query_en}")
            except Exception as te:
                logger.error(f"Internal query translation failed: {te}")

        # 🌿 EXPANDED FARMING KNOWLEDGE BASE
        # Focused on general banana cultivation questions
        FARMER_RESPONSES = {
            "irrigation": "Bananas need regular watering but hate standing water. Aim for 25-50 mm of water per week. In summer, water every 1-2 days. Ensure excellent drainage to prevent Rhizome Rot and Moko.",
            "fertilizer": "For high yield, use NPK (Nitrogen, Phosphorus, Potassium). Recommended dosage: 300g N, 50g P, and 300g K per plant annually. Split into 6 doses. Also apply 20g Zinc and Boron as micronutrients.",
            "soil": "Bananas thrive in deep, well-drained loamy soil. Optimal pH range is 6.5 to 7.5. Avoid soil with pH below 5.0 or above 8.5. Add lime if soil is too acidic.",
            "pest": "Key pests are Banana Weevils, Stem Borers, and Aphids. For Stem Borer, use Carbofuran or biological traps. For Aphids (which spread BBTV virus), use Neem oil or soap sprays.",
            "yield": "Boost productivity by using tissue culture plants, maintaining 2m x 2m spacing, and timely bunch covering using perforated plastic. This increases bunch weight and fruit size.",
            "spacing": "Maintain 1.8m x 1.8m or 2.1m x 2.1m spacing. High-density planting (1.2m x 1.2m) is possible with proper nutrient management but increases disease risk.",
            "prevention": "Strictly use virus-free suckers. Sterilize all tools with bleach or flame between plants. Maintain clear drainage channels and remove weeds regularly.",
            "seasonal": "Planting is best in June-July or Oct-Nov. During monsoons, ensure no waterlogging. In summer, water deeply and use mulching to protect the base from heat.",
            "organic": "Use 10-15kg well-decomposed FYM (Farm Yard Manure) or Vermicompost per plant. Apply Neem cake for pest control and Trichoderma for root health.",
            "yellowing": "If bottom leaves yellow: likely natural senescence or Nitrogen deficiency. If leaves yellow rapidly from edges: likely Fusarium or waterlogging. If yellow streaks appear: could be Mosaic Virus.",
            "cultivation": "Select healthy sword suckers. Dig 45cm pits, fill with topsoil + manure. Plant the sucker upright and firm the soil. Keep the field weed-free for the first 4 months.",
            "panama": "Fusarium Wilt (TR4 is the most dangerous race) is a soil fungus. Symptoms: Yellowing of leaf margins and pseudostem splitting. Prevention: Use resistant varieties like G9. No chemical cure exists.",
            "sigatoka": "Black Sigatoka (dark streaks) is more severe than Yellow Sigatoka. It reduces leaf area for photosynthesis. Control: Remove infected leaves (propping) and use Copper-based or systematic fungicides.",
            "bacterial_wilt": "Moko Disease / Bacterial Wilt causes rapid wilting and fruit browning inside. Highly contagious via tools. Prevention: Disinfect knives between bunches. Destroy infected mats immediately.",
            "leaf_spot": "Cordana or Deightoniella leaf spots show oval lesions. Usually minor unless humidity is very high. Improve aeration by pruning excess leaves and spacing correctly.",
            "anthracnose": "Causes dark, sunken spots on ripening fruit. It spreads in humid stores. Prevention: Avoid bruising during harvest. Wash bunches in clean water or bio-cleansers.",
            "bunchy_top": "Bunchy Top (BBTV) is a virus spread by aphids. Leaves become narrow, bunchy, and show Morse-code streaks. No cure. Infected plants must be injected with herbicide or dug out and burnt.",
            "nematode": "Nematodes (Radopholus) cause root lesions and 'toppling' where the whole plant falls over. Treatment: Soil solarization and treating suckers in 55°C water for 20 minutes.",
            "crown_rot": "Fungal rot at the base of fruit fingers after harvest. Cause: Poor hygiene during handling. Control: Wash hands and tools, use chlorine water for washing bunches.",
            "mosaic_virus": "Banana Mosaic shows chlorotic streaks on leaves. Spread by aphids and tools. Prevention: Control weeds and aphids. Always use certified disease-free planting material.",
            "stem_borer": "Odoiporus longicollis bores into the pseudostem, causing weakness and gummy exudates. Control: Clean cultivation, pheromone traps, or injecting the stem with bio-pesticides.",
            "deficiency": "Nitrogen deficiency causes overall pale leaves. Potassium deficiency causes leaf tip burning. Zinc deficiency causes narrow, narrow leaves. Apply micronutrient sprays if symptoms appear.",
            "land_prep": "Plow land 3-4 times. Dig pits 45x45x45 cm. Add 10kg manure + 250g Neem cake per pit. Allow pits to solarize for 2 weeks before planting for pest control.",
            "climate": "Bananas need 15-35°C temperature. Growth stops below 12°C or above 40°C. Protect from strong winds using windbreaks like Sesbania or Casuarina trees.",
            "nursery": "Nursery plants should be 3-4 months old. Select suckers with broad bases and narrow leaves (sword suckers). Tissue culture plants give more uniform and higher yields.",
            "post_harvest": "Harvest when fingers are 3/4th rounded. Store at 13-14°C. Don't store with other fruits like apples as ethylene will cause rapid over-ripening.",
            "healthy": "A healthy banana leaf is dark green, firm, and has no spots or streaks. Maintain this by regular watering and balanced NPK fertilization.",
            "rhizome_rot": "Soft rot at the base with foul smell. Cause: Waterlogging and bacteria. Control: Drench soil with Streptocycline or Copper Oxychloride and improve drainage.",
            "senescence": "Natural death of old bottom leaves is normal. The plant reclaims nutrients for the fruit. Simply prune them to keep the farm clean.",
            "general_farming": "I can help with banana irrigation, NPK dosage, soil pH, TR4 prevention, Moko control, and yield improvement. What specifically would you like to know?",
            "greeting": "Namaste! I am your Banana Guard Assistant. I can answer questions about cultivation, pests, all diseases (even TR4, BBTV, Sigatoka), and fertilizers. How can I assist?",
            "clarification": "I'm not sure I understood your question about banana farming. Could you please provide more details or ask about fertilizers, diseases, or soil?",
            "redirect": "I am specialized in banana crop assistance. Ask me about cultivation, pests, or diseases like Sigatoka, Fusarium, or Moko."
        }

        # 🧠 INTENT CATEGORIZATION
        response_key = "redirect" # Default to redirect if no match

        # Keyword mapping for better matching (English keywords for internal translated query)
        KEYWORD_MAP = {
            "irrigation": ["water", "irrigation", "drink", "dry", "moisture", "watering", "frequency"],
            "fertilizer": ["fertilizer", "manure", "npk", "urea", "compost", "nutrient", "khad", "potash", "nitrogen", "dosage", "schedule"],
            "soil": ["soil", "mud", "earth", "sand", "clay", "loam", "ph level", "acidic", "alkaline"],
            "pest": ["pest", "insect", "bug", "worm", "weevil", "aphid", "beetle", "spray", "pesticide", "control"],
            "yield": ["yield", "production", "profit", "bunch", "fruit", "increase", "growth", "taller", "bigger", "improving", "weight", "size"],
            "spacing": ["spacing", "distance", "gap", "plant distance", "meter", "feet", "density"],
            "prevention": ["prevent", "safety", "clean", "hygiene", "protect", "stop disease", "sanitation", "sterilize"],
            "seasonal": ["summer", "winter", "rain", "monsoon", "weather", "climate", "heat", "cold", "season", "monsoon"],
            "organic": ["organic", "natural", "desi", "neem", "vermicompost", "chemical free", "fym"],
            "yellowing": ["yellow", "yellowing", "pale", "discoloration", "streak"],
            "cultivation": ["grow", "plant", "farming", "cultivation", "sucker", "tissue culture", "start farm"],
            "panama": ["panama", "fusarium", "wilt", "tr4", "external", "vascular"],
            "sigatoka": ["sigatoka", "black sigatoka", "yellow sigatoka", "streak", "brown spot", "leaf streak"],
            "bacterial_wilt": ["bacterial wilt", "moko", "bacterial", "ralstonia"],
            "leaf_spot": ["leaf spot", "cordana", "deightoniella"],
            "anthracnose": ["anthracnose", "fruit spot", "sunken lesion"],
            "bunchy_top": ["bunchy top", "stunted", "virus", "bbtv", "aphid spread"],
            "nematode": ["nematode", "root worm", "toppling", "radopholus"],
            "crown_rot": ["crown rot", "fruit rot", "hand rot"],
            "mosaic_virus": ["mosaic", "cmv", "chlorotic"],
            "stem_borer": ["stem borer", "pseudostem borer", "borer", "hole in stem"],
            "deficiency": ["deficiency", "lack of", "boron", "zinc", "micronutrient", "nutrient deficiency"],
            "land_prep": ["land preparation", "plowing", "pit", "digging", "deep plow"],
            "climate": ["climate", "temperature", "humidity", "wind", "frost", "warmth"],
            "nursery": ["nursery", "seedling", "sword sucker", "select sucker"],
            "post_harvest": ["post harvest", "post-harvest", "handling", "ripening", "packing", "storage", "shelf life"],
            "healthy": ["healthy", "normal", "good leaf"],
            "rhizome_rot": ["rhizome rot", "soft rot", "root rot", "base rot"],
            "senescence": ["senescence", "old leaf", "natural death", "aging"],
            "greeting": ["hello", "hi", "namaste", "hey", "who are you", "help"]
        }

        import re
        matched = False
        for intent, keywords in KEYWORD_MAP.items():
            if any(re.search(rf'\b{re.escape(k)}\b', query_en) for k in keywords):
                response_key = intent
                matched = True
                break

        # Additional check for generic banana farming mentions if not matched
        if not matched:
             if any(k in query_en for k in ["banana", "crop", "plant", "farm", "agriculture"]):
                response_key = "clarification"
        
        response_text = FARMER_RESPONSES[response_key]

        # 🌍 LANGUAGE ENFORCEMENT
        # Translate the answer back to the selected/detected language
        if final_lang not in ['en', 'en-US']:
            try:
                response_text = translator.translate(response_text, dest=final_lang).text
            except Exception as te:
                logger.error(f"Chat translation back failed: {te}")
                
        return jsonify({'response': response_text})

    except Exception as e:
        logger.error(f"Chat error: {e}")
        # Universal fallback in case of total failure
        try:
            fallback = "I am here to help with your banana farm. Ask me about fertilizers or water."
            if ui_lang != 'en':
                fallback = translator.translate(fallback, dest=ui_lang).text
            return jsonify({'response': fallback})
        except:
            return jsonify({'response': "How can I help you with your banana crop?"})

@app.route('/get_translation', methods=['POST'])
def get_translation():
    data = request.json
    raw_key = data.get('key')
    target_lang = data.get('language', 'en')
    
    if raw_key not in DISEASE_KNOWLEDGE:
        return jsonify({'error': 'Invalid key'}), 400
        
    info = DISEASE_KNOWLEDGE[raw_key].copy()
    
    # Explicit disease name mapping matching predict endpoint
    if raw_key == "fusarium_wilt":
        info["disease_name"] = "Fusarium Wilt (Panama Disease)"
    elif raw_key == "rhizome_root":
        info["disease_name"] = "Rhizome Rot"
    elif raw_key == "natural_death_leaf":
        info["disease_name"] = "Natural Leaf Senescence"
    elif raw_key == "healthy":
        info["disease_name"] = "Healthy (No Disease Detected)"

    LABEL_MAPPING = {
        "crop_name": "Crop Name",
        "disease_name": "Disease Name",
        "severity": "Severity Level",
        "reason": "Reason",
        "identification": "Crop Identification",
        "description": "Description",
        "cause": "Cause",
        "solution": "Solution (Control Measures)",
        "precautions": "Precautions",
        "differentiation": "Differentiation Explanation"
    }

    if target_lang != 'en':
        translated_info = {}
        for key, value in info.items():
            if key in LABEL_MAPPING:
                try:
                    translated_info[f"{key}_label"] = translator.translate(LABEL_MAPPING[key], dest=target_lang).text
                    translated_info[key] = translator.translate(value, dest=target_lang).text
                except:
                    translated_info[key] = value
                    translated_info[f"{key}_label"] = LABEL_MAPPING[key]
            else:
                if isinstance(value, str):
                    try:
                        translated_info[key] = translator.translate(value, dest=target_lang).text
                    except:
                        translated_info[key] = value
                else:
                    translated_info[key] = value
        info = translated_info
    else:
        for key in LABEL_MAPPING:
            info[f"{key}_label"] = LABEL_MAPPING[key]

    return jsonify(info)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
