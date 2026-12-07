using BigDataMlLabs;
using BigDataMlLabs.Lab3;
using Microsoft.ML;

Console.WriteLine("=== Lab 3 (p.2): Anomaly Detection Using Saved PCA Model ===\n");

var modelPath = SolutionPaths.GetModelPath("lab3-skab-pca-model.zip");
if (!File.Exists(modelPath))
{
    Console.WriteLine($"Model file not found: {modelPath}");
    Console.WriteLine("Run BigDataMlLabs.Lab3.Trainer first to train and save the model.");
    return;
}

// load full pipeline (Concatenate + NormalizeMinMax + RandomizedPca)
var mlContext = new MLContext();
var trainedModel = mlContext.Model.Load(modelPath, out _);
Console.WriteLine($"Loaded model: {modelPath}\n");

using var predictionEngine = mlContext.Model.CreatePredictionEngine<SensorReading, AnomalyPrediction>(trainedModel);

(string Title, SensorReading Reading)[] testReadings =
[
    (
        "Reading #1 - normal steady-state pump operation (~70C, flow 32.2)",
        new SensorReading
        {
            Accelerometer1Rms = 0.027f,
            Accelerometer2Rms = 0.040f,
            Current = 1.08f,
            Pressure = 0.06f,
            Temperature = 70.3f,
            Thermocouple = 25.0f,
            Voltage = 230.6f,
            VolumeFlowRateRms = 32.2f,
        }
    ),
    (
        "Reading #2 - normal operation from unseen valve2 run (~68.6C, flow 32.0)",
        new SensorReading
        {
            Accelerometer1Rms = 0.0276f,
            Accelerometer2Rms = 0.0392f,
            Current = 1.29f,
            Pressure = 0.055f,
            Temperature = 68.6f,
            Thermocouple = 24.37f,
            Voltage = 241.1f,
            VolumeFlowRateRms = 32.0f,
        }
    ),
    (
        "Reading #3 - outlet valve partially closed (flow drop to 26.5 + higher current)",
        new SensorReading
        {
            Accelerometer1Rms = 0.028f,
            Accelerometer2Rms = 0.041f,
            Current = 1.45f,
            Pressure = 0.12f,
            Temperature = 70.1f,
            Thermocouple = 25.0f,
            Voltage = 230.4f,
            VolumeFlowRateRms = 26.5f,
        }
    ),
    (
        "Reading #4 - severe blockage / pressure anomaly (pressure -1.10, flow 24.5)",
        new SensorReading
        {
            Accelerometer1Rms = 0.029f,
            Accelerometer2Rms = 0.042f,
            Current = 1.65f,
            Pressure = -1.10f,
            Temperature = 69.8f,
            Thermocouple = 24.9f,
            Voltage = 229.5f,
            VolumeFlowRateRms = 24.5f,
        }
    ),
];

foreach (var (title, reading) in testReadings)
{
    var prediction = predictionEngine.Predict(reading);
    var status = prediction.IsAnomaly ? "ANOMALY DETECTED" : "NORMAL";

    Console.WriteLine(title);
    Console.WriteLine($"  Status:        {status}");
    Console.WriteLine($"  Anomaly Score: {prediction.Score:F4} (default threshold: 0.50)");
    Console.WriteLine();
}
