using Microsoft.ML.Data;

namespace BigDataMlLabs.Lab2;

// Maps all 10 columns (9 water chemistry features + Potability label)
public sealed class WaterSample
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

    [LoadColumn(9), ColumnName("Label")]
    public bool Potability { get; set; }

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

public sealed class WaterPrediction
{
    [ColumnName("PredictedLabel")]
    public bool IsPotable { get; set; }

    public float Score { get; set; }
}
