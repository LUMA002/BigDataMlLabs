using BigDataMlLabs;
using BigDataMlLabs.Lab1;
using Microsoft.ML;

Console.WriteLine("=== Lab 1 (p.2): PCOS Prediction Using Saved Model ===\n");

var modelPath = SolutionPaths.GetModelPath("lab1-pcos-model.zip");
if (!File.Exists(modelPath))
{
    Console.WriteLine($"Model file not found: {modelPath}");
    Console.WriteLine("Run BigDataMlLabs.Lab1.Trainer first to train and save the model.");
    return;
}

// Load restores the full pipeline (missing-value means + min/max scaler + trained weights)
var mlContext = new MLContext();
var trainedModel = mlContext.Model.Load(modelPath, out _);
Console.WriteLine($"Loaded model: {modelPath}\n");

// PredictionEngine is NOT thread-safe (ok for console (single-threaded))
using var predictionEngine = mlContext.Model.CreatePredictionEngine<PcosPatient, PcosPrediction>(trainedModel);

(string Title, PcosPatient Patient)[] testCases =
[
    (
        "Patient #1 - low clinical risk (normal profile)",
        new PcosPatient
        {
            Age = 28, Bmi = 21.5f, CycleType = 2, CycleLengthDays = 5,
            Fsh = 6.5f, Lh = 3.2f, Amh = 2.1f,
            WeightGain = 0, HairGrowth = 0, SkinDarkening = 0,
            HairLoss = 0, Pimples = 0, FastFood = 0,
            FollicleNoLeft = 4, FollicleNoRight = 4, EndometriumMm = 8.0f,
        }
    ),
    (
        "Patient #2 - clear PCOS symptoms (high risk)",
        new PcosPatient
        {
            Age = 26, Bmi = 29.4f, CycleType = 4, CycleLengthDays = 8,
            Fsh = 4.8f, Lh = 11.5f, Amh = 9.2f,
            WeightGain = 1, HairGrowth = 1, SkinDarkening = 1,
            HairLoss = 1, Pimples = 1, FastFood = 1,
            FollicleNoLeft = 14, FollicleNoRight = 16, EndometriumMm = 9.5f,
        }
    ),
    (
        "Patient #3 - borderline case with missing AMH lab result (NaN)",
        new PcosPatient
        {
            Age = 31, Bmi = 26.0f, CycleType = 4, CycleLengthDays = 6,
            Fsh = 5.5f, Lh = 6.0f, Amh = float.NaN,
            WeightGain = 1, HairGrowth = 0, SkinDarkening = 0,
            HairLoss = 0, Pimples = 1, FastFood = 1,
            FollicleNoLeft = 9, FollicleNoRight = 8, EndometriumMm = 8.5f,
        }
    ),
];

foreach (var (title, patient) in testCases)
{
    var prediction = predictionEngine.Predict(patient);
    var diagnosis = prediction.PredictedHasPcos ? "PCOS detected (YES)" : "No PCOS (NO)";

    Console.WriteLine(title);
    Console.WriteLine($"  Prediction:  {diagnosis}");
    Console.WriteLine($"  Probability: {prediction.Probability:P2}");
    Console.WriteLine($"  Raw Score:   {prediction.Score:F4}");
    Console.WriteLine();
}
