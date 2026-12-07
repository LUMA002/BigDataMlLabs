using BigDataMlLabs.Lab4;
using Microsoft.Extensions.ML;
using Microsoft.Extensions.Primitives;
using Microsoft.ML;

namespace BigDataMlLabs.Lab4.WebApi;

// Microsoft.Extensions.ML's built-in FromFile() only loads native ML.NET .zip archives, not raw .onnx files.
public sealed class OnnxModelLoader : ModelLoader
{
    private readonly ITransformer _model;

    public OnnxModelLoader(string onnxModelPath)
    {
        if (!File.Exists(onnxModelPath))
        {
            throw new FileNotFoundException(
                $"ONNX model not found at '{onnxModelPath}'. Run BigDataMlLabs.Lab4.OnnxExporter first.",
                onnxModelPath);
        }

        var mlContext = new MLContext();
        var emptyData = mlContext.Data.LoadFromEnumerable<WaterFeatures>([]);

        // `Fit` doesn't train anything; it binds the schema to the ONNX graph once at startup
        _model = mlContext.Transforms.ApplyOnnxModel(
                outputColumnNames: ["PredictedLabel.output", "Score.output"],
                inputColumnNames: WaterFeatures.FeatureColumns,
                modelFile: onnxModelPath)
            .Fit(emptyData);
    }

    public override ITransformer GetModel() => _model;

    public override IChangeToken GetReloadToken() => new CancellationChangeToken(CancellationToken.None);
}
