// i18n.js - Lightweight multi-language support (English / Telugu)

const translations = {
  en: {
    nav_home: "Home", nav_history: "History", nav_admin: "Admin",
    title: "🌱 Smart Crop Recommendation System",
    subtitle: "Enter your soil nutrients and climate conditions to get the best crop recommendation.",
    label_n: "Nitrogen (N) kg/ha", label_p: "Phosphorus (P) kg/ha", label_k: "Potassium (K) kg/ha",
    label_temp: "Temperature (°C)", label_humidity: "Humidity (%)", label_ph: "Soil pH", label_rainfall: "Rainfall (mm)",
    btn_predict: " Recommend Crop", btn_weather: " Autofill Weather",
    weather_note: "\"Autofill Weather\" uses your browser location + a weather API to fill temperature & humidity automatically.",
    result_heading: "Recommended Crop", confidence_label: "Model confidence score",
    view_crop_info: "View Crop Details & Fertilizer Tips", top3_heading: "Top 3 Recommendations",
    info_season: "Season:", info_water: "Water Requirement:", info_yield: "Expected Yield:",
    info_fertilizer: "Fertilizer Recommendation:", btn_again: "Try Another Prediction",
    history_heading: "Prediction History",
  },
  te: {
    nav_home: "హోమ్", nav_history: "చరిత్ర", nav_admin: "అడ్మిన్",
    title: "🌱 స్మార్ట్ పంట సిఫార్సు వ్యవస్థ",
    subtitle: "ఉత్తమ పంట సిఫార్సు పొందడానికి మీ మట్టి పోషకాలు మరియు వాతావరణ పరిస్థితులను నమోదు చేయండి.",
    label_n: "నత్రజని (N) kg/ha", label_p: "భాస్వరం (P) kg/ha", label_k: "పొటాషియం (K) kg/ha",
    label_temp: "ఉష్ణోగ్రత (°C)", label_humidity: "తేమ (%)", label_ph: "నేల pH", label_rainfall: "వర్షపాతం (mm)",
    btn_predict: " పంటను సిఫార్సు చేయండి", btn_weather: " వాతావరణం ఆటోఫిల్",
    weather_note: "\"వాతావరణం ఆటోఫిల్\" మీ స్థానాన్ని ఉపయోగించి ఉష్ణోగ్రత మరియు తేమను స్వయంచాలకంగా పూరిస్తుంది.",
    result_heading: "సిఫార్సు చేయబడిన పంట", confidence_label: "మోడల్ నమ్మక స్కోరు",
    view_crop_info: "పంట వివరాలు & ఎరువుల సూచనలు చూడండి", top3_heading: "టాప్ 3 సిఫార్సులు",
    info_season: "సీజన్:", info_water: "నీటి అవసరం:", info_yield: "ఆశించిన దిగుబడి:",
    info_fertilizer: "ఎరువుల సిఫార్సు:", btn_again: "మరో అంచనా ప్రయత్నించండి",
    history_heading: "అంచనాల చరిత్ర",
  },
};

function applyLanguage(lang) {
  const dict = translations[lang] || translations.en;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });
  localStorage.setItem("crop_lang", lang);
}

document.addEventListener("DOMContentLoaded", () => {
  const select = document.getElementById("langSwitch");
  const saved = localStorage.getItem("crop_lang") || "en";
  if (select) {
    select.value = saved;
    select.addEventListener("change", (e) => applyLanguage(e.target.value));
  }
  applyLanguage(saved);
});
