import "./PredictionResult.css";
import type { PredictionResponse } from "../types";

interface PredictionResultProps {
  result: PredictionResponse;
}

function PredictionResult({ result }: PredictionResultProps) {
  const topPrediction = result.predictions[0];
  const otherPredictions = result.predictions.slice(1);

  return (
    <section className="prediction-card">
      <div className="top-prediction">
        <span className="result-label">Best match</span>

        <h2>{topPrediction.breed}</h2>

        <div className="top-confidence">
          {(topPrediction.confidence * 100).toFixed(2)}%
        </div>

        <p>confidence</p>
      </div>

      <div className="other-predictions">
        <h3>Other possibilities</h3>

        {otherPredictions.map((prediction) => {
          const percentage = prediction.confidence * 100;

          return (
            <div
              className="prediction-row"
              key={prediction.breed}
            >
              <div className="prediction-info">
                <span>{prediction.breed}</span>

                <span>
                  {percentage.toFixed(2)}%
                </span>
              </div>

              <div className="confidence-bar">
                <div
                  className="confidence-fill"
                  style={{
                    width: `${percentage}%`,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default PredictionResult;