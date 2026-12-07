using BigDataMlLabs;
using BigDataMlLabs.Lab4;
using BigDataMlLabs.Lab4.WebApi;
using Microsoft.Extensions.ML;
using Scalar.AspNetCore;

var builder = WebApplication.CreateBuilder(args);

var onnxModelPath = SolutionPaths.GetModelPath("lab4-water-model.onnx");

builder.Services.AddOpenApi();

// PredictionEngine is NOT thread-safe, but PredictionEnginePool is
builder.Services.AddPredictionEnginePool<WaterFeatures, OnnxWaterPrediction>();
builder.Services.AddOptions<PredictionEnginePoolOptions<WaterFeatures, OnnxWaterPrediction>>()
    .Configure(options => options.ModelLoader = new OnnxModelLoader(onnxModelPath));

var app = builder.Build();

app.MapOpenApi();
app.MapScalarApiReference(static options =>
{
    options.Title = "Lab 4 - Water Quality ONNX API";
    options.Theme = ScalarTheme.DeepSpace;
});

app.MapGet("/", static () => Results.Redirect("/scalar"))
    .ExcludeFromDescription();

app.MapGet("/health", () => Results.Ok(new
{
    Status = "Healthy",
    ModelFile = Path.GetFileName(onnxModelPath),
    Engine = "ML.NET + ONNX Runtime (PredictionEnginePool)",
}))
.WithName("HealthCheck")
.WithSummary("Verify API and ONNX model readiness");

app.MapPost("/predict", static (
    WaterPredictRequest request,
    PredictionEnginePool<WaterFeatures, OnnxWaterPrediction> pool) =>
{
    var input = new WaterFeatures
    {
        Ph = request.Ph ?? float.NaN,
        Hardness = request.Hardness ?? float.NaN,
        Solids = request.Solids ?? float.NaN,
        Chloramines = request.Chloramines ?? float.NaN,
        Sulfate = request.Sulfate ?? float.NaN,
        Conductivity = request.Conductivity ?? float.NaN,
        OrganicCarbon = request.OrganicCarbon ?? float.NaN,
        Trihalomethanes = request.Trihalomethanes ?? float.NaN,
        Turbidity = request.Turbidity ?? float.NaN,
    };

    var hasMissingValues =
        request.Ph is null || request.Hardness is null || request.Solids is null ||
        request.Chloramines is null || request.Sulfate is null || request.Conductivity is null ||
        request.OrganicCarbon is null || request.Trihalomethanes is null || request.Turbidity is null;

    var prediction = pool.Predict(input);

    return Results.Ok(new WaterPredictResponse(
        IsPotable: prediction.IsPotable,
        Verdict: prediction.IsPotable ? "POTABLE (safe to drink)" : "NOT POTABLE (unsafe)",
        RawScore: MathF.Round(prediction.RawScore, 4),
        ImputedMissingValues: hasMissingValues));
})
.WithName("PredictWaterQuality")
.WithSummary("Predict water potability using the exported ONNX FastForest model");

app.Run();

// Nullable floats allow JSON null values for missing sensors without failing System.Text.Json deserialization.
public sealed record WaterPredictRequest(
    float? Ph = 6.8f,
    float? Hardness = 240f,
    float? Solids = 39000f,
    float? Chloramines = 9.5f,
    float? Sulfate = 190f,
    float? Conductivity = 375f,
    float? OrganicCarbon = 11.4f,
    float? Trihalomethanes = 73f,
    float? Turbidity = 3.8f);

public sealed record WaterPredictResponse(
    bool IsPotable,
    string Verdict,
    float RawScore,
    bool ImputedMissingValues);
