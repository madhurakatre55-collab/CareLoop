"""Multilingual localization helpers (English, Hindi, Marathi) for CareLoop."""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "mr": "मराठी (Marathi)",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "app_title": {
        "en": "CareLoop: Agentic Recovery Guardian",
        "hi": "CareLoop: एजेंटिक रिकवरी गार्जियन",
        "mr": "CareLoop: एजंटिक रिकव्हरी गार्डियन",
    },
    "app_tagline": {
        "en": "CareLoop turns discharge chaos into a guided, safe, and accountable recovery journey.",
        "hi": "CareLoop डिस्चार्ज की उलझन को एक सुरक्षित, सरल और भरोसेमंद रिकवरी यात्रा में बदलता है।",
        "mr": "CareLoop डिस्चार्जचा गोंधळ एका मार्गदर्शित, सुरक्षित आणि जबाबदार बरे होण्याच्या प्रवासात बदलते.",
    },
    "problem_statement": {
        "en": (
            "After hospital discharge, patients and caregivers must understand fragmented medical records, "
            "complex prescriptions, and medical instructions without a reliable way to ensure that care is "
            "safely followed at home. Missed medicines, misunderstood instructions, delayed follow-ups, "
            "and unrecognized warning signs can lead to preventable complications and readmissions."
        ),
        "hi": (
            "अस्पताल से छुट्टी मिलने के बाद, मरीज़ों और देखभाल करने वालों को बिखरे हुए मेडिकल रिकॉर्ड, जटिल पर्चों "
            "और निर्देशों को बिना किसी भरोसेमंद सहायता के समझना पड़ता है। छूटी हुई दवाइयाँ, गलत समझे गए निर्देश, "
            "देरी से फॉलो-अप और न पहचाने गए खतरे के संकेत रोके जा सकने वाली जटिलताओं का कारण बन सकते हैं।"
        ),
        "mr": (
            "रुग्णालयातून डिस्चार्ज मिळाल्यानंतर रुग्ण आणि काळजीवाहकांना विखुरलेली वैद्यकीय कागदपत्रे, गुंतागुंतीची "
            "प्रिस्क्रिप्शन्स आणि सूचना घरी सुरक्षितपणे पाळल्या जात आहेत का याची खात्री नसते. चुकलेली औषधे, "
            "चुकीचा अर्थ लावलेल्या सूचना, उशीर झालेला फॉलो-अप आणि न ओळखलेली धोक्याची लक्षणे त्रास वाढवू शकतात."
        ),
    },
    "disclaimer_banner": {
        "en": "Prototype Notice: CareLoop is NOT a medical device and does NOT replace doctors, pharmacists, nurses, or emergency care. In an emergency, call 108 / 112 or visit the nearest hospital.",
        "hi": "प्रोटोटाइप सूचना: CareLoop कोई मेडिकल डिवाइस नहीं है और यह डॉक्टर, फार्मासिस्ट, नर्स या आपातकालीन देखभाल की जगह नहीं लेता। आपातकाल में तुरंत 108 / 112 पर कॉल करें।",
        "mr": "प्रोटोटाइप सूचना: CareLoop हे वैद्यकीय उपकरण नाही आणि ते डॉक्टर, फार्मासिस्ट, परिचारिका किंवा आपत्कालीन सेवेची जागा घेत नाही. आपत्कालीन परिस्थितीत १०८ / ११२ वर कॉल करा.",
    },
    "ai_extraction_disclaimer": {
        "en": "AI Verification Notice: Automated document extraction (and offline parsing) may contain errors or omissions. Always verify medicines, doses, allergies, and dates against original hospital records or with a doctor/pharmacist before acting.",
        "hi": "AI सत्यापन सूचना: स्वचालित दस्तावेज़ निष्कर्षण में त्रुटियाँ या छूटी हुई जानकारी हो सकती है। किसी भी कदम से पहले मूल अस्पताल रिकॉर्ड या डॉक्टर/फार्मासिस्ट से दवाइयों, खुराक, एलर्जी और तारीखों की पुष्टि अवश्य करें।",
        "mr": "AI पडताळणी सूचना: स्वयंचलित दस्तऐवज विश्लेषणात चुका किंवा उणीवा असू शकतात. कोणतीही कृती करण्यापूर्वी मूळ रुग्णालय कागदपत्रे किंवा डॉक्टर/फार्मासिस्टकडून औषधे, मात्रा, ॲलर्जी आणि तारखांची खात्री करा.",
    },
    "privacy_notice_short": {
        "en": "Privacy Notice: CareLoop processes your recovery plan, symptom notes, and uploaded files temporarily in volatile memory to guide home care. Files are not permanently saved by default, optional Gemini AI parsing runs only with consent (store=False), and sensitive identifiers are masked. Click 'Delete My Data' or 'Clear Session' in the sidebar at any time to erase everything.",
        "hi": "गोपनीयता सूचना: CareLoop घर पर देखभाल के लिए आपके रिकवरी प्लान, लक्षण और अपलोड की गई फ़ाइलों को केवल अस्थायी सत्र मेमोरी में संसाधित करता है। फ़ाइलें स्थायी रूप से सहेजी नहीं जातीं। साइडबार में 'Delete My Data' या 'Clear Session' से सब कुछ तुरंत हटाया जा सकता है।",
        "mr": "गोपनीयता सूचना: CareLoop घरी काळजीसाठी तुमचा रिकव्हरी प्लॅन, लक्षणे आणि अपलोड केलेल्या फाइल्स केवळ तात्पुरत्या सेशन मेमरीमध्ये वापरते. फाइल्स कायमस्वरूपी साठवल्या जात नाहीत. साइडबारमधील 'Delete My Data' किंवा 'Clear Session' वापरून सर्व डेटा त्वरित हटवता येतो.",
    },
    "closed_loop_title": {
        "en": "Closed-loop recovery workflow",
        "hi": "क्लोज्ड-लूप रिकवरी प्रक्रिया",
        "mr": "क्लोज्ड-लूप रिकव्हरी प्रणाली",
    },
    "loop_step_1": {"en": "1. Hospital discharge plan", "hi": "1. अस्पताल डिस्चार्ज प्लान", "mr": "१. डिस्चार्ज प्लॅन"},
    "loop_step_2": {"en": "2. Simple home actions", "hi": "2. सरल घरेलू कदम", "mr": "२. सोप्या घरगुती कृती"},
    "loop_step_3": {"en": "3. Adherence & symptom tracking", "hi": "3. दवा व लक्षण ट्रैकिंग", "mr": "३. औषधे व लक्षणे नोंद"},
    "loop_step_4": {"en": "4. Risk detection", "hi": "4. जोखिम पहचान", "mr": "४. धोका ओळखणे"},
    "loop_step_5": {"en": "5. Notification & escalation", "hi": "5. सूचना व एस्कलेशन", "mr": "५. सूचना व पाठपुरावा"},
    "loop_step_6": {"en": "6. Next-clinic handoff", "hi": "6. क्लिनिक हैंडऑफ", "mr": "६. डॉक्टर भेटीचा सारांश"},
    "role_card_patient_desc": {
        "en": "Plain-language schedule, voice read-aloud, dose taps & symptom check-in.",
        "hi": "सरल भाषा में दवा योजना, वॉइस सहायता और लक्षण जांच।",
        "mr": "सोप्या भाषेत औषधांचे वेळापत्रक, आवाज सहाय्य आणि लक्षणे नोंद.",
    },
    "role_card_caregiver_desc": {
        "en": "Daily care tasks, home vitals, care-gap alerts & doctor prep notes.",
        "hi": "दैनिक देखभाल कार्य, होम वाइटल्स, गैप अलर्ट और डॉक्टर नोट्स।",
        "mr": "दैनिक काळजी कामे, घरगुती तपासण्या, उणीवा सूचना व डॉक्टर नोट्स.",
    },
    "role_card_doctor_desc": {
        "en": "Concise clinical brief, safety draft approval & QR clinic handoff.",
        "hi": "संक्षिप्त क्लिनिकल सारांश, सुरक्षा ड्राफ्ट समीक्षा और QR हैंडऑफ।",
        "mr": "संक्षिप्त वैद्यकीय अहवाल, सुरक्षा ड्राफ्ट तपासणी व QR हैंडऑफ.",
    },
    "sidebar_role_label": {
        "en": "Demo role view",
        "hi": "डेमो भूमिका चुनें",
        "mr": "डेमो भूमिका निवडा",
    },
    "role_patient": {
        "en": "Patient view",
        "hi": "मरीज़ दृश्य",
        "mr": "रुग्ण दृश्य",
    },
    "role_caregiver": {
        "en": "Caregiver view",
        "hi": "देखभालकर्ता दृश्य",
        "mr": "काळजीवाहक दृश्य",
    },
    "role_doctor": {
        "en": "Doctor view",
        "hi": "डॉक्टर दृश्य",
        "mr": "डॉक्टर दृश्य",
    },
    "sidebar_patient_select": {
        "en": "Active patient profile",
        "hi": "सक्रिय मरीज़ प्रोफ़ाइल",
        "mr": "सक्रिय रुग्ण प्रोफाइल",
    },
    "sidebar_language": {
        "en": "Language",
        "hi": "भाषा",
        "mr": "भाषा",
    },
    "sidebar_a11y_heading": {
        "en": "Accessibility & voice",
        "hi": "सुगम्यता और आवाज़",
        "mr": "सुलभता आणि आवाज",
    },
    "large_text_label": {
        "en": "Large text mode",
        "hi": "बड़े अक्षर मोड",
        "mr": "मोठा मजकूर मोड",
    },
    "high_contrast_label": {
        "en": "High-contrast mode",
        "hi": "उच्च-कंट्रास्ट मोड",
        "mr": "उच्च-कॉन्ट्रास्ट मोड",
    },
    "voice_mode_label": {
        "en": "Voice read-aloud helper",
        "hi": "वॉइस पढ़कर सुनाने की सुविधा",
        "mr": "आवाजात वाचून दाखवण्याची सुविधा",
    },
    "nav_overview": {
        "en": "Today's recovery plan",
        "hi": "आज का रिकवरी प्लान",
        "mr": "आजचा रिकव्हरी प्लॅन",
    },
    "nav_documents": {
        "en": "Upload records",
        "hi": "दस्तावेज़ अपलोड करें",
        "mr": "कागदपत्रे अपलोड करा",
    },
    "nav_timeline": {
        "en": "Recovery timeline",
        "hi": "रिकवरी टाइमलाइन",
        "mr": "रिकव्हरी टाइमलाइन",
    },
    "nav_activity": {
        "en": "Agent activity feed",
        "hi": "एजेंट गतिविधि फ़ीड",
        "mr": "एजंट कृती फीड",
    },
    "nav_notifications": {
        "en": "Alert center",
        "hi": "अलर्ट केंद्र",
        "mr": "सूचना केंद्र",
    },
    "nav_symptoms": {
        "en": "Symptom check-in",
        "hi": "लक्षण जांच",
        "mr": "लक्षणे नोंदवा",
    },
    "meds_heading": {
        "en": "Today's medicines (simple guide)",
        "hi": "आज की दवाइयाँ (सरल मार्गदर्शिका)",
        "mr": "आजची औषधे (सोपी माहिती)",
    },
    "followups_heading": {
        "en": "Upcoming doctor follow-ups & prep checklist",
        "hi": "आगामी डॉक्टर फॉलो-अप और तैयारी सूची",
        "mr": "पुढील डॉक्टर भेटी आणि तयारीची यादी",
    },
    "followup_booked": {
        "en": "Booked",
        "hi": "बुक किया गया",
        "mr": "नोंदणी झाली",
    },
    "followup_unbooked": {
        "en": "Not booked yet",
        "hi": "अभी बुक नहीं है",
        "mr": "अद्याप नोंदणी नाही",
    },
    "diet_heading": {
        "en": "Food, water & gentle activity",
        "hi": "खान-पान और हल्की गतिविधि",
        "mr": "आहार, पाणी आणि हलका व्यायाम",
    },
    "warning_heading": {
        "en": "Warning signs — when to seek help",
        "hi": "चेतावनी संकेत — मदद कब लें",
        "mr": "धोक्याची लक्षणे — मदत कधी घ्यावी",
    },
    "questions_heading": {
        "en": "Questions for your next doctor visit",
        "hi": "अगले डॉक्टर विज़िट के लिए सवाल",
        "mr": "पुढील डॉक्टर भेटीसाठी प्रश्न",
    },
    "save_question_btn": {
        "en": "Save question",
        "hi": "सवाल जोड़ें",
        "mr": "प्रश्न जतन करा",
    },
    "symptom_select_label": {
        "en": "What symptom are you noticing?",
        "hi": "आपको कौन-सा लक्षण महसूस हो रहा है?",
        "mr": "तुम्हाला कोणते लक्षण जाणवत आहे?",
    },
    "symptom_severity_label": {
        "en": "How strong does it feel?",
        "hi": "लक्षण कितना तेज़ महसूस हो रहा है?",
        "mr": "लक्षण किती तीव्र जाणवत आहे?",
    },
    "symptom_notes_label": {
        "en": "Optional details (when did it start, what were you doing?)",
        "hi": "अतिरिक्त जानकारी (कब शुरू हुआ, आप क्या कर रहे थे?)",
        "mr": "ऐच्छिक माहिती (कधी सुरू झाले, तुम्ही काय करत होता?)",
    },
    "symptom_submit_btn": {
        "en": "Log symptom & run safety check",
        "hi": "लक्षण दर्ज करें और सुरक्षा जांचें",
        "mr": "लक्षण नोंदवा आणि सुरक्षा तपासा",
    },
    "why_label": {
        "en": "Why",
        "hi": "क्यों लें",
        "mr": "का घ्यावे",
    },
    "warning_label": {
        "en": "Watch for",
        "hi": "ध्यान दें",
        "mr": "लक्ष ठेवा",
    },
    "btn_taken": {
        "en": "I took this",
        "hi": "मैंने ले ली",
        "mr": "मी औषध घेतले",
    },
    "btn_given": {
        "en": "Mark given",
        "hi": "दिया गया चिह्नित करें",
        "mr": "दिले म्हणून नोंदवा",
    },
    "btn_missed": {
        "en": "Missed",
        "hi": "छूट गई",
        "mr": "चुकले",
    },
    "btn_needs_help": {
        "en": "Needs help",
        "hi": "मदद चाहिए",
        "mr": "मदत हवी आहे",
    },
    "status_taken": {
        "en": "Taken",
        "hi": "ली गई",
        "mr": "घेतले",
    },
    "status_pending": {
        "en": "Due today",
        "hi": "आज बाकी",
        "mr": "आज बाकी",
    },
    "status_missed": {
        "en": "Missed / Overdue",
        "hi": "छूटी / देरी",
        "mr": "चुकले / उशीर",
    },
    "status_needs_help": {
        "en": "Needs help",
        "hi": "मदद आवश्यक",
        "mr": "मदत हवी",
    },
    "risk_green": {
        "en": "On track (Green)",
        "hi": "ठीक चल रहा है (हरा)",
        "mr": "योग्य मार्गावर (हिरवा)",
    },
    "risk_yellow": {
        "en": "Caution — review needed (Yellow)",
        "hi": "सावधानी — समीक्षा आवश्यक (पीला)",
        "mr": "सावधान — तपासणी आवश्यक (पिवळा)",
    },
    "risk_red": {
        "en": "Urgent attention needed (Red)",
        "hi": "तत्काल ध्यान आवश्यक (लाल)",
        "mr": "तातडीने लक्ष आवश्यक (लाल)",
    },
    "listen_plan_btn": {
        "en": "Listen to today's recovery plan",
        "hi": "आज का रिकवरी प्लान सुनें",
        "mr": "आजचा रिकव्हरी प्लॅन ऐका",
    },
    "stop_audio_btn": {
        "en": "Stop voice",
        "hi": "आवाज़ रोकें",
        "mr": "आवाज थांबवा",
    },
    "caregiver_tasks_heading": {
        "en": "Today's caregiver care-circle tasks",
        "hi": "आज के देखभाल कार्य",
        "mr": "आजची काळजीवाहकाची कामे",
    },
    "caregiver_vitals_heading": {
        "en": "Home vitals & symptom log",
        "hi": "घर पर वाइटल्स और लक्षण दर्ज करें",
        "mr": "घरगुती तपासण्या व लक्षणे नोंदवा",
    },
    "care_gaps_heading": {
        "en": "Detected care gaps & missing items",
        "hi": "पहचाने गए देखभाल अंतराल और लंबित जांच",
        "mr": "आढळलेल्या उणीवा आणि प्रलंबित कामे",
    },
    "doctor_handoff_heading": {
        "en": "Doctor visit handoff brief (human-in-the-loop)",
        "hi": "डॉक्टर विज़िट हैंडऑफ सारांश",
        "mr": "डॉक्टर भेटीचा संक्षिप्त अहवाल",
    },
    "run_agent_btn": {
        "en": "Run Guardian Safety & Gap Check",
        "hi": "गार्जियन सुरक्षा और गैप जांच चलाएं",
        "mr": "गार्डियन सुरक्षा आणि उणीव तपासणी चालवा",
    },
    "reset_demo_btn": {
        "en": "Reset demo data",
        "hi": "डेमो डेटा रीसेट करें",
        "mr": "डेमो डेटा रीसेट करा",
    },
    "severity_mild": {"en": "Mild", "hi": "हल्का", "mr": "सौम्य"},
    "severity_moderate": {"en": "Moderate", "hi": "मध्यम", "mr": "मध्यम"},
    "severity_severe": {"en": "Severe", "hi": "गंभीर", "mr": "तीव्र"},
}

SYMPTOM_LABELS: dict[str, dict[str, str]] = {
    "dizziness": {
        "en": "Dizziness or lightheadedness",
        "hi": "चक्कर या सिर हल्का लगना",
        "mr": "चक्कर येणे किंवा डोके हलके वाटणे",
    },
    "sweating_or_shakiness": {
        "en": "Unusual sweating, shakiness, or weakness",
        "hi": "अचानक पसीना, कंपकंपी या कमजोरी",
        "mr": "असामान्य घाम, थरथर किंवा अशक्तपणा",
    },
    "mild_fatigue": {
        "en": "Mild tiredness / fatigue",
        "hi": "हल्की थकान",
        "mr": "थोडा थकवा",
    },
    "fever": {
        "en": "Fever or chills",
        "hi": "बुखार या ठंड लगना",
        "mr": "ताप किंवा थंडी वाजणे",
    },
    "wound_redness_or_oozing": {
        "en": "Wound redness, swelling, or oozing",
        "hi": "घाव पर लालिमा, सूजन या रिसाव",
        "mr": "जखमेवर लालसरपणा, सूज किंवा स्राव",
    },
    "chest_pain": {
        "en": "Chest pain, tightness, or pressure (URGENT)",
        "hi": "सीने में दर्द, जकड़न या दबाव (तत्काल)",
        "mr": "छातीत दुखणे, जडपणा किंवा दाब (तातडीचे)",
    },
    "shortness_of_breath": {
        "en": "Shortness of breath / difficulty breathing (URGENT)",
        "hi": "सांस फूलना या सांस लेने में कठिनाई (तत्काल)",
        "mr": "श्वास लागणे किंवा श्वास घेण्यास त्रास (तातडीचे)",
    },
}


def t(key: str, lang: str = "en") -> str:
    """Return translated UI copy with English fallback."""
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    return entry.get(lang) or entry.get("en") or key


def symptom_label(code: str, lang: str = "en") -> str:
    """Return localized symptom display name for a symptom code."""
    entry = SYMPTOM_LABELS.get(code)
    if not entry:
        return code.replace("_", " ").capitalize()
    return entry.get(lang) or entry.get("en") or code


def pick_localized(value: Any, lang: str = "en") -> Any:
    """Resolve a localized dict {en, hi, mr} or return plain string/list directly."""
    if isinstance(value, dict):
        if lang in value and value[lang]:
            return value[lang]
        return value.get("en", next(iter(value.values()), ""))
    return value
