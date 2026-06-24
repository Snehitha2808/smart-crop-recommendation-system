// script.js - Smart Crop Recommendation System
// Handles: client-side validation, weather API autofill (bonus feature)

// IMPORTANT: Replace with your own OpenWeatherMap API key to enable autofill.
const WEATHER_API_KEY = "YOUR_OPENWEATHERMAP_API_KEY";

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("cropForm");
  if (form) {
    form.addEventListener("submit", (e) => {
      const inputs = form.querySelectorAll("input[required]");
      let valid = true;
      inputs.forEach((input) => {
        if (input.value === "" || isNaN(parseFloat(input.value))) {
          valid = false;
          input.classList.add("is-invalid");
        } else {
          input.classList.remove("is-invalid");
        }
      });
      if (!valid) {
        e.preventDefault();
        alert("Please fill all fields with valid numeric values.");
      }
    });
  }

  const weatherBtn = document.getElementById("fetchWeatherBtn");
  if (weatherBtn) {
    weatherBtn.addEventListener("click", fetchWeatherAndAutofill);
  }
});

function fetchWeatherAndAutofill() {
  if (!navigator.geolocation) {
    alert("Geolocation is not supported by your browser.");
    return;
  }
  if (WEATHER_API_KEY === "YOUR_OPENWEATHERMAP_API_KEY") {
    alert("Weather API key not configured. Set WEATHER_API_KEY in static/js/script.js to enable this feature.");
    return;
  }

  navigator.geolocation.getCurrentPosition(async (pos) => {
    const { latitude, longitude } = pos.coords;
    try {
      const url = `https://api.openweathermap.org/data/2.5/weather?lat=${latitude}&lon=${longitude}&appid=${WEATHER_API_KEY}&units=metric`;
      const res = await fetch(url);
      const data = await res.json();
      if (data.main) {
        document.querySelector('input[name="temperature"]').value = data.main.temp;
        document.querySelector('input[name="humidity"]').value = data.main.humidity;
      }
    } catch (err) {
      console.error("Weather fetch failed:", err);
      alert("Could not fetch weather data. Please enter values manually.");
    }
  }, () => {
    alert("Location permission denied. Please enter values manually.");
  });
}
