export interface Prediction {
  breed: string;
  confidence: number;
}

export interface PredictionResponse {
  filename: string;
  predictions: Prediction[];
}