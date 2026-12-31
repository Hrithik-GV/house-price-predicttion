import { useState } from "react";
import "./App.css";
import ModelReport from "./ModelReport";

const locations = [
  "Adyar", "Anna Nagar", "Chrompet", "Karapakkam",
  "KK Nagar", "T Nagar", "Velachery",
];

const numberFields = [
  { name: "area_sqft", label: "Floor area (sq ft)", min: 0.01, step: 0.01, initial: 1100 },
  { name: "bedrooms", label: "Bedrooms", min: 1, step: 1, initial: 2 },
  { name: "bathrooms", label: "Bathrooms", min: 1, step: 1, initial: 1 },
  { name: "property_age", label: "Property age (years)", min: 0, step: 1, initial: 10 },
];

const rupees = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

export default function App() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function predictPrice(event) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const house = Object.fromEntries(fields);

    // HTML form values arrive as text. FastAPI expects these four as numbers.
    for (const { name } of numberFields) {
      house[name] = Number(house[name]);
    }

    setResult(null);
    setError("");
    setLoading(true);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(house),
      });

      if (!response.ok) {
        if (response.status === 422) {
          throw new Error("Check the house details and try again.");
        }
        throw new Error("The prediction service could not complete the request. Check the FastAPI terminal.");
      }

      const prediction = await response.json();
      setResult(prediction);
    } catch (err) {
      setError(err.message || "Could not reach the prediction service.");
    } finally {
      setLoading(false);
    }
  }

  function clearPrediction() {
    setResult(null);
    setError("");
  }

  return (
    
    <main>
      <h1>Chennai house price predictor</h1>
      <p>Enter the property details to estimate its sale price using historical Chennai sales.</p>

      <form onSubmit={predictPrice} onChange={clearPrediction}>
        <fieldset disabled={loading}>
          <legend>House details</legend>
          <div className="fields">
            <label>
              Location
              <select name="location" defaultValue="Chrompet">
                {locations.map((place) => <option key={place}>{place}</option>)}
              </select>
            </label>

            {numberFields.map(({ name, label, min, step, initial }) => (
              <label key={name}>
                {label}
                <input
                  name={name}
                  type="number"
                  min={min}
                  step={step}
                  defaultValue={initial}
                  required
                />
              </label>
            ))}

            <label>
              Parking available
              <select name="parking" defaultValue="Yes">
                <option>Yes</option>
                <option>No</option>
              </select>
            </label>
          </div>

          <button type="submit">
            {loading ? "Estimating…" : "Predict price"}
          </button>
        </fieldset>
      </form>

      <div aria-live="polite">
        {error && <p role="alert">{error}</p>}
        {result && (
          <section className="estimate">
            <h2>Estimated sale price</h2>
            <strong>{rupees.format(result.predicted_price_inr)}</strong>
            <p>₹{result.predicted_price_lakh.toFixed(2)} lakh</p>
          </section>
        )}
      </div>
      <ModelReport />
    </main>
  );
}