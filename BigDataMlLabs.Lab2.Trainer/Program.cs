using BigDataMlLabs;
using BigDataMlLabs.Lab2;
using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;
using Microsoft.ML.Transforms;

Console.WriteLine("=== Lab 2: Water Quality Classification (FastForest / Random Forest, ML.NET) ===\n");

var mlContext = new MLContext(seed: 42);
var datasetPath = SolutionPaths.GetDatasetPath("Lab2", "water_potability.csv");
var modelPath = SolutionPaths.GetModelPath("lab2-water-model.zip", ensureDirectory: true);

var data = mlContext.Data.LoadFromTextFile<WaterSample>(
    path: datasetPath,
    hasHeader: true,
    separatorChar: ',');

var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);

// a lot of data cells is missed (Sulfate, ph, Trihalomethanes)
var missingValuePairs = Array.ConvertAll(
    WaterSample.FeatureColumns,
    static col => new InputOutputColumnPair(col, col));

// Key Random Forest hyperparameters:
// - NumberOfTrees: how many independent trees vote together (more trees = smoother, less variance)
// - NumberOfLeaves: max splits per tree (deeper trees catch non-linear interactions in noisy data)
// - MinimumExampleCountPerLeaf: stops leaves from fitting tiny 1-2 row (prevents overfitting)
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
    .Append(mlContext.Transforms.Concatenate("Features", WaterSample.FeatureColumns))
    .Append(mlContext.BinaryClassification.Trainers.FastForest(trainerOptions));

Console.WriteLine("Running 5-fold cross-validation...");
var cvResults = mlContext.BinaryClassification.CrossValidateNonCalibrated(
    data: data,
    estimator: pipeline,
    numberOfFolds: 5,
    labelColumnName: "Label",
    seed: 42);

Console.WriteLine("\n--- 5-Fold Cross-Validation (average across 5 folds) ---");
Console.WriteLine($"  Accuracy:  {cvResults.Average(static f => f.Metrics.Accuracy):P2}");
Console.WriteLine($"  ROC AUC:   {cvResults.Average(static f => f.Metrics.AreaUnderRocCurve):F4}");
Console.WriteLine($"  F1-Score:  {cvResults.Average(static f => f.Metrics.F1Score):P2}");
Console.WriteLine($"  Precision: {cvResults.Average(static f => f.Metrics.PositivePrecision):P2}");
Console.WriteLine($"  Recall:    {cvResults.Average(static f => f.Metrics.PositiveRecall):P2}");

Console.WriteLine("\nTraining on 80% split and evaluating on 20% test set...");
var model = pipeline.Fit(split.TrainSet);
var predictions = model.Transform(split.TestSet);
var metrics = mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

// for drinking water, FP (calling dirty water "potable") - big mistake
Console.WriteLine("\n--- Test Metrics (20%) ---");
Console.WriteLine($"  Accuracy:                       {metrics.Accuracy:P2}");
Console.WriteLine($"  ROC AUC:                        {metrics.AreaUnderRocCurve:F4}");
Console.WriteLine($"  PR AUC:                         {metrics.AreaUnderPrecisionRecallCurve:F4}");
Console.WriteLine($"  F1-Score:                       {metrics.F1Score:P2}");
Console.WriteLine($"  Positive Precision (Potable):   {metrics.PositivePrecision:P2}");
Console.WriteLine($"  Positive Recall    (Potable):   {metrics.PositiveRecall:P2}");
Console.WriteLine($"  Negative Precision (Unsafe):    {metrics.NegativePrecision:P2}");
Console.WriteLine($"  Negative Recall    (Unsafe):    {metrics.NegativeRecall:P2}");

Console.WriteLine("\n--- Confusion Matrix ---");
Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

mlContext.Model.Save(model, split.TrainSet.Schema, modelPath);
Console.WriteLine($"Model saved to: {modelPath}");
