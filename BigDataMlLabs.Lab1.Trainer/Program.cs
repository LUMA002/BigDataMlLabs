using BigDataMlLabs;
using BigDataMlLabs.Lab1;
using Microsoft.ML;
using Microsoft.ML.Transforms;

Console.WriteLine("=== Lab 1: PCOS Medical Diagnosis (Logistic Regression, ML.NET) ===\n");

// MLContext is the main entry point (similar to DbContext in EF Core: a catalog of operations)
// Fixed seed makes splits and training repeatable across runs
var mlContext = new MLContext(seed: 42);

var datasetPath = SolutionPaths.GetDatasetPath("Lab1", "pcos_clean.csv");
var modelPath = SolutionPaths.GetModelPath("lab1-pcos-model.zip", ensureDirectory: true);

Console.WriteLine($"Loading dataset: {datasetPath}");

// IDataView is lazy and immutable (similar to IQueryable): rows are streamed only during Fit/Evaluate
var data = mlContext.Data.LoadFromTextFile<PcosPatient>(
    path: datasetPath,
    hasHeader: true,
    separatorChar: ',');

var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);

// ReplaceMissingValues fills NaN cells (like missing AMH/FastFood) with the column mean learned during Fit.
var missingValuePairs = Array.ConvertAll(
    PcosPatient.FeatureColumns,
    static col => new InputOutputColumnPair(col, col));

// Pipeline (estimator like recipe, IQueryable) until Fit() is called:
// 1) replace NaNs
// 2) pack all 16 columns into a single numeric "Features" vector (required by ML.NET trainers)
// 3) scale features to [0, 1] - important for linear models like SDCA
// (Stochastic Dual Coordinate Ascent - стохастичний двоїстий покоординатний підйом,
// якщо град. спуск - до дна, то цей навпаки - до вершини)
// so large numbers don't dominate 0/1 flags
// 4) train logistic regression
var pipeline = mlContext.Transforms.ReplaceMissingValues(
        missingValuePairs,
        MissingValueReplacingEstimator.ReplacementMode.Mean)
    .Append(mlContext.Transforms.Concatenate("Features", PcosPatient.FeatureColumns))
    .Append(mlContext.Transforms.NormalizeMinMax("Features"))
    .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
        labelColumnName: "Label",
        featureColumnName: "Features"));

// DS - 541 rows (small)
Console.WriteLine("Running 5-fold cross-validation...");
var cvResults = mlContext.BinaryClassification.CrossValidate(
    data: data,
    estimator: pipeline,
    numberOfFolds: 5,
    labelColumnName: "Label",
    seed: 42);

var cvAccuracy = cvResults.Average(static fold => fold.Metrics.Accuracy);
var cvAuc = cvResults.Average(static fold => fold.Metrics.AreaUnderRocCurve);
var cvF1 = cvResults.Average(static fold => fold.Metrics.F1Score);
var cvPrecision = cvResults.Average(static fold => fold.Metrics.PositivePrecision);
var cvRecall = cvResults.Average(static fold => fold.Metrics.PositiveRecall);

Console.WriteLine("\n--- 5-Fold Cross-Validation (average across 5 folds) ---");
Console.WriteLine($"  Accuracy:  {cvAccuracy:P2}");
Console.WriteLine($"  ROC AUC:   {cvAuc:F4}");
Console.WriteLine($"  F1-Score:  {cvF1:P2}");
Console.WriteLine($"  Precision: {cvPrecision:P2}");
Console.WriteLine($"  Recall:    {cvRecall:P2}");

Console.WriteLine("\nTraining on 80% split and evaluating on 20% test set...");
var model = pipeline.Fit(split.TrainSet);

// Transform runs test rows through the trained model and adds PredictedLabel, Probability, and Score columns.
var predictions = model.Transform(split.TestSet);
var metrics = mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: "Label");

// In my case (medical screening), Recall is critical: missing a sick patient (FN) is worse than an extra checkup (FP)
Console.WriteLine("\n--- Test Metrics (20%) ---");
Console.WriteLine($"  Accuracy:                  {metrics.Accuracy:P2}");
Console.WriteLine($"  ROC AUC:                   {metrics.AreaUnderRocCurve:F4}");
Console.WriteLine($"  PR AUC:                    {metrics.AreaUnderPrecisionRecallCurve:F4}");
Console.WriteLine($"  F1-Score:                  {metrics.F1Score:P2}");
Console.WriteLine($"  Positive Precision (PCOS): {metrics.PositivePrecision:P2}");
Console.WriteLine($"  Positive Recall    (PCOS): {metrics.PositiveRecall:P2}");
Console.WriteLine($"  LogLoss:                   {metrics.LogLoss:F4}");

Console.WriteLine("\n--- Confusion Matrix ---");
Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

mlContext.Model.Save(model, split.TrainSet.Schema, modelPath);
Console.WriteLine($"Model saved to: {modelPath}");
