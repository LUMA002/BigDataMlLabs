using BigDataMlLabs;
using BigDataMlLabs.Lab2;
using Microsoft.ML;

Console.WriteLine("=== Lab 2 (p.2): Water Quality Prediction Using Saved Model ===\n");

var modelPath = SolutionPaths.GetModelPath("lab2-water-model.zip");
if (!File.Exists(modelPath))
{
    Console.WriteLine($"Model file not found: {modelPath}");
    Console.WriteLine("Run BigDataMlLabs.Lab2.Trainer first to train and save the model.");
    return;
}

var mlContext = new MLContext();
var trainedModel = mlContext.Model.Load(modelPath, out _);
Console.WriteLine($"Loaded model: {modelPath}\n");

using var predictionEngine = mlContext.Model.CreatePredictionEngine<WaterSample, WaterPrediction>(trainedModel);

(string Title, WaterSample Sample)[] testSamples =
[
    (
        "Sample #1 - balanced pH with low sulfate level",
        new WaterSample
        {
            Ph = 6.8f, Hardness = 240f, Solids = 39000f, Chloramines = 9.5f,
            Sulfate = 190f, Conductivity = 375f, OrganicCarbon = 11.4f,
            Trihalomethanes = 73f, Turbidity = 3.8f,
        }
    ),
    (
        "Sample #2 - elevated pH, sulfates, and trihalomethanes",
        new WaterSample
        {
            Ph = 8.4f, Hardness = 225f, Solids = 22000f, Chloramines = 8.1f,
            Sulfate = 360f, Conductivity = 365f, OrganicCarbon = 18.4f,
            Trihalomethanes = 100f, Turbidity = 4.6f,
        }
    ),
    (
        "Sample #3 - alkaline water with high conductivity and turbidity",
        new WaterSample
        {
            Ph = 9.6f, Hardness = 230f, Solids = 26000f, Chloramines = 6.2f,
            Sulfate = 380f, Conductivity = 560f, OrganicCarbon = 17.5f,
            Trihalomethanes = 88f, Turbidity = 5.4f,
        }
    ),
    (
        "Sample #4 - missing sensor readings (pH and Sulfate are NaN)",
        new WaterSample
        {
            Ph = float.NaN, Hardness = 195f, Solids = 21000f, Chloramines = 7.1f,
            Sulfate = float.NaN, Conductivity = 420f, OrganicCarbon = 14.0f,
            Trihalomethanes = 65f, Turbidity = 3.9f,
        }
    ),
];

foreach (var (title, sample) in testSamples)
{
    var prediction = predictionEngine.Predict(sample);
    var verdict = prediction.IsPotable ? "POTABLE (safe to drink)" : "NOT POTABLE (unsafe)";

    Console.WriteLine(title);
    Console.WriteLine($"  Prediction: {verdict}");
    Console.WriteLine($"  Raw Score:  {prediction.Score:F4}");
    Console.WriteLine();
}
