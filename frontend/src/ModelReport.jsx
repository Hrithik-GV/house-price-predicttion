import { useEffect, useState } from "react";

const charts = [
  ["model_comparison.png", "Validation error for each regression model"],
  ["actual_vs_predicted.png", "Actual and predicted prices on the test sales"],
  ["price_distribution.png", "Distribution of training sale prices"],
  ["price_by_location.png", "Median training sale price by neighbourhood"],
  ["area_vs_price.png", "Floor area compared with sale price"],
];

export default function ModelReport() {
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/reports/model_metrics.json")
      .then((response) => {
        if (!response.ok) throw new Error("Could not load the model report.");
        return response.json();
      })
      .then(setMetrics)
      .catch(() => setError("Could not load the model report. Check that Phase 5 generated it."));
  }, []);

  return (
    <section className="report">
      <h2>Model performance</h2>
      {error && <p role="alert">{error}</p>}
      {!metrics && !error && <p>Loading model scores…</p>}

      {metrics && (
        <>
          <p>Selected model: <strong>{metrics.best_model}</strong></p>
          <p>
            On the reserved test sales, its predictions differed from recorded
            prices by <strong>₹{(metrics.test_results.MAE / 100000).toFixed(2)} lakh</strong> on
            average. Its test R² was {metrics.test_results.R2.toFixed(3)}.
          </p>

          <details>
            <summary>Compare validation errors and view all five graphs</summary>
            <ul>
              {metrics.validation_results.map((row) => (
                <li key={row.Model}>
                  {row.Model}: ₹{(row.MAE / 100000).toFixed(2)} lakh average error
                </li>
              ))}
            </ul>
            {charts.map(([file, description]) => (
              <img
                key={file}
                src={`/api/reports/charts/${file}`}
                alt={description}
                loading="lazy"
              />
            ))}
          </details>
        </>
      )}
    </section>
  );
}