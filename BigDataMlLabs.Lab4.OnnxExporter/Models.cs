using Microsoft.ML.Data;

namespace BigDataMlLabs.Lab4;

// Input features only (no Label) - used for ONNX export schema and inference in WebApi.
// Keeping 'Label' out of the ONNX graph helps external clients (Python, WebApi, etc.) never pass a dummy Label.
public class WaterFeatures
{
    [LoadColumn(0)]
    public float Ph { get; set; }

    [LoadColumn(1)]
    public float Hardness { get; set; }

    [LoadColumn(2)]
    public float Solids { get; set; }

    [LoadColumn(3)]
    public float Chloramines { get; set; }

    [LoadColumn(4)]
    public float Sulfate { get; set; }

    [LoadColumn(5)]
    public float Conductivity { get; set; }

    [LoadColumn(6)]
    public float OrganicCarbon { get; set; }

    [LoadColumn(7)]
    public float Trihalomethanes { get; set; }

    [LoadColumn(8)]
    public float Turbidity { get; set; }

    public static readonly string[] FeatureColumns =
    [
        nameof(Ph),
        nameof(Hardness),
        nameof(Solids),
        nameof(Chloramines),
        nameof(Sulfate),
        nameof(Conductivity),
        nameof(OrganicCarbon),
        nameof(Trihalomethanes),
        nameof(Turbidity),
    ];
}

// Training row schema with the Potability label from `.csv`.
public sealed class WaterTrainingSample : WaterFeatures
{
    [LoadColumn(9), ColumnName("Label")]
    public bool Potability { get; set; }
}

public sealed class NativeWaterPrediction
{
    [ColumnName("PredictedLabel")]
    public bool IsPotable { get; set; }

    public float Score { get; set; }
}


public sealed class OnnxWaterPrediction
{
    [ColumnName("PredictedLabel")]
    public bool[] PredictedLabel { get; set; } = [];

    [ColumnName("Score")]
    public float[] Score { get; set; } = [];

    public bool IsPotable => PredictedLabel is [var value, ..] && value;
    public float RawScore => Score is [var value, ..] ? value : float.NaN;
}
