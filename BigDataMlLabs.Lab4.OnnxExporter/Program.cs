using BigDataMlLabs;
using BigDataMlLabs.Lab4;
using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;
using Microsoft.ML.Transforms;

Console.WriteLine("=== Lab 4 (p.1): Train Water Quality Model & Export to ONNX ===\n");

var mlContext = new MLContext(seed: 42);
var datasetPath = SolutionPaths.GetDatasetPath("Lab2", "water_potability.csv");
var onnxPath = SolutionPaths.GetModelPath("lab4-water-model.onnx", ensureDirectory: true);

var data = mlContext.Data.LoadFromTextFile<WaterTrainingSample>(
    path: datasetPath,
    hasHeader: true,
    separatorChar: ',');

var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);

var missingValuePairs = Array.ConvertAll(
    WaterFeatures.FeatureColumns,
    static col => new InputOutputColumnPair(col, col));

var trainerOptions = new FastForestBinaryTrainer.Options
{
    LabelColumnName = "Label",
    FeatureColumnName = "Features",
    NumberOfTrees = 300,
    NumberOfLeaves = 64,
    MinimumExampleCountPerLeaf = 4,
};

var pipeline = mlContext.Transforms.ReplaceMissingValues(
        missingValuePairs,
        MissingValueReplacingEstimator.ReplacementMode.Mean)
    .Append(mlContext.Transforms.Concatenate("Features", WaterFeatures.FeatureColumns))
    .Append(mlContext.BinaryClassification.Trainers.FastForest(trainerOptions));

Console.WriteLine("Training FastForest model on 80% of water_potability.csv...");
var nativeModel = pipeline.Fit(split.TrainSet);

var metrics = mlContext.BinaryClassification.EvaluateNonCalibrated(
    nativeModel.Transform(split.TestSet),
    labelColumnName: "Label");

Console.WriteLine("\n--- Native ML.NET Hold-out Test Metrics (20%) ---");
Console.WriteLine($"  Accuracy:                       {metrics.Accuracy:P2}");
Console.WriteLine($"  ROC AUC:                        {metrics.AreaUnderRocCurve:F4}");
Console.WriteLine($"  F1-Score:                       {metrics.F1Score:P2}");
Console.WriteLine($"  Positive Precision (Potable):   {metrics.PositivePrecision:P2}");
Console.WriteLine($"  Negative Recall    (Unsafe):    {metrics.NegativeRecall:P2}");

// export
var emptyFeatureData = mlContext.Data.LoadFromEnumerable<WaterFeatures>([]);
using (var stream = File.Create(onnxPath))
{
    mlContext.Model.ConvertToOnnx(nativeModel, emptyFeatureData, stream);
}

var onnxSizeKb = new FileInfo(onnxPath).Length / 1024.0;
Console.WriteLine($"\nExported ONNX model to: {onnxPath} ({onnxSizeKb:F1} KB)");

// Verify the exported ONNX file by loading it back
// Fit(emptyFeatureData) doesn't retrain anything; it only binds the input/output schema for the transformer.
var onnxModel = mlContext.Transforms.ApplyOnnxModel(
        outputColumnNames: ["PredictedLabel.output", "Score.output"],
        inputColumnNames: WaterFeatures.FeatureColumns,
        modelFile: onnxPath)
    .Fit(emptyFeatureData);

using var nativeEngine = mlContext.Model.CreatePredictionEngine<WaterFeatures, NativeWaterPrediction>(nativeModel);
using var onnxEngine = mlContext.Model.CreatePredictionEngine<WaterFeatures, OnnxWaterPrediction>(onnxModel);

(string Title, WaterFeatures Sample)[] testSamples =
[
    (
        "Sample #1 - balanced pH with low sulfate",
        new WaterFeatures
        {
            Ph = 6.8f, Hardness = 240f, Solids = 39000f, Chloramines = 9.5f,
            Sulfate = 190f, Conductivity = 375f, OrganicCarbon = 11.4f,
            Trihalomethanes = 73f, Turbidity = 3.8f,
        }
    ),
    (
        "Sample #2 - elevated pH, sulfates, and trihalomethanes",
        new WaterFeatures
        {
            Ph = 8.4f, Hardness = 225f, Solids = 22000f, Chloramines = 8.1f,
            Sulfate = 360f, Conductivity = 365f, OrganicCarbon = 18.4f,
            Trihalomethanes = 100f, Turbidity = 4.6f,
        }
    ),
    (
        "Sample #3 - missing sensor readings (pH and Sulfate are NaN)",
        new WaterFeatures
        {
            Ph = float.NaN, Hardness = 195f, Solids = 21000f, Chloramines = 7.1f,
            Sulfate = float.NaN, Conductivity = 420f, OrganicCarbon = 14.0f,
            Trihalomethanes = 65f, Turbidity = 3.9f,
        }
    ),
];

Console.WriteLine("\n--- Native ML.NET vs Exported ONNX Verification ---");
foreach (var (title, sample) in testSamples)
{
    var nativePred = nativeEngine.Predict(sample);
    var onnxPred = onnxEngine.Predict(sample);

    Console.WriteLine(title);
    Console.WriteLine($"  Native ML.NET: {(nativePred.IsPotable ? "POTABLE" : "NOT POTABLE"),-11} | Score = {nativePred.Score:F4}");
    Console.WriteLine($"  ONNX Runtime:  {(onnxPred.IsPotable ? "POTABLE" : "NOT POTABLE"),-11} | Score = {onnxPred.RawScore:F4}");
}
