using BigDataMlLabs;
using BigDataMlLabs.Lab3;
using Microsoft.ML;
using Microsoft.ML.Trainers;

Console.WriteLine("=== Lab 3: Anomaly Detection on SKAB Sensor Data (RandomizedPca, ML.NET) ===\n");

var mlContext = new MLContext(seed: 42);
var skabRoot = SolutionPaths.GetDatasetPath("Lab3", "SKAB");
var modelPath = SolutionPaths.GetModelPath("lab3-skab-pca-model.zip", ensureDirectory: true);

// valve1 (16 experiments), valve2 (4 experiments) - both share the same pump operating mode
// (normal flow ~32, temp ~70C). SKAB's anomaly-free.csv is in a different high-flow mode (~125).
var valve1Data = mlContext.Data.LoadFromTextFile<SensorReading>(
    path: Path.Combine(skabRoot, "valve1", "*.csv"),
    hasHeader: true,
    separatorChar: ';');

var valve2Data = mlContext.Data.LoadFromTextFile<SensorReading>(
    path: Path.Combine(skabRoot, "valve2", "*.csv"),
    hasHeader: true,
    separatorChar: ';');

var split = mlContext.Data.TrainTestSplit(valve1Data, testFraction: 0.2, seed: 42);

// keeps only normal rows (anomaly == 0) in the 80% training split (upperBound is exclusive)
var normalTrainData = mlContext.Data.FilterRowsByColumn(
    split.TrainSet,
    columnName: "Label",
    lowerBound: 0.0,
    upperBound: 0.5);

// scaling is mandatory here (bcs of distance measuring by PCA) - otherwise Voltage (~230)
// would completely drown out vibration sensors (~0.03). fixZero: false shifts each sensor's actual [min, max] to [0, 1].
// Rank = 2 projects 8 correlated sensors onto a 2D subspace.
var pcaOptions = new RandomizedPcaTrainer.Options
{
    FeatureColumnName = "Features",
    Rank = 2,
    Seed = 42,
};

var pipeline = mlContext.Transforms.Concatenate("Features", SensorReading.FeatureColumns)
    .Append(mlContext.Transforms.NormalizeMinMax("Features", fixZero: false))
    .Append(mlContext.AnomalyDetection.Trainers.RandomizedPca(pcaOptions));

Console.WriteLine("Training RandomizedPca on normal valve1 telemetry (80% split, anomalies excluded)...");
var model = pipeline.Fit(normalTrainData);

// 20% hold-out split from valve1
var valve1Metrics = mlContext.AnomalyDetection.Evaluate(
    model.Transform(split.TestSet),
    labelColumnName: "Label",
    falsePositiveCount: 50);

// unseen before
var valve2Metrics = mlContext.AnomalyDetection.Evaluate(
    model.Transform(valve2Data),
    labelColumnName: "Label",
    falsePositiveCount: 50);

Console.WriteLine("\n--- Evaluation on valve1 hold-out test set (20%) ---");
Console.WriteLine($"  ROC AUC:                      {valve1Metrics.AreaUnderRocCurve:F4}");
Console.WriteLine($"  Detection Rate @ 50 FP:       {valve1Metrics.DetectionRateAtFalsePositiveCount:P2}");

Console.WriteLine("\n--- Evaluation on valve2 (4 files) ---");
Console.WriteLine($"  ROC AUC:                      {valve2Metrics.AreaUnderRocCurve:F4}");
Console.WriteLine($"  Detection Rate @ 50 FP:       {valve2Metrics.DetectionRateAtFalsePositiveCount:P2}");

mlContext.Model.Save(model, normalTrainData.Schema, modelPath);
Console.WriteLine($"\nModel saved to: {modelPath}");
