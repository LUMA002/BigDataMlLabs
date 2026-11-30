using Microsoft.ML.Data;

namespace BigDataMlLabs.Lab1;

// LoadColumn indexes match pcos_clean.csv. Columns 0 and 1 are patient IDs (just noise), so we skip them
public sealed class PcosPatient
{
    [LoadColumn(2), ColumnName("Label")]
    public bool HasPcos { get; set; }

    [LoadColumn(3)]
    public float Age { get; set; }

    [LoadColumn(6)]
    public float Bmi { get; set; }

    // 2 = regular cycle, 4 = irregular cycle
    [LoadColumn(11)]
    public float CycleType { get; set; }

    [LoadColumn(12)]
    public float CycleLengthDays { get; set; }

    [LoadColumn(18)]
    public float Fsh { get; set; }

    [LoadColumn(19)]
    public float Lh { get; set; }

    [LoadColumn(25)]
    public float Amh { get; set; }

    [LoadColumn(30)]
    public float WeightGain { get; set; }

    [LoadColumn(31)]
    public float HairGrowth { get; set; }

    [LoadColumn(32)]
    public float SkinDarkening { get; set; }

    [LoadColumn(33)]
    public float HairLoss { get; set; }

    [LoadColumn(34)]
    public float Pimples { get; set; }

    [LoadColumn(35)]
    public float FastFood { get; set; }

    [LoadColumn(39)]
    public float FollicleNoLeft { get; set; }

    [LoadColumn(40)]
    public float FollicleNoRight { get; set; }

    [LoadColumn(43)]
    public float EndometriumMm { get; set; }

    public static readonly string[] FeatureColumns =
    [
        nameof(Age),
        nameof(Bmi),
        nameof(CycleType),
        nameof(CycleLengthDays),
        nameof(Fsh),
        nameof(Lh),
        nameof(Amh),
        nameof(WeightGain),
        nameof(HairGrowth),
        nameof(SkinDarkening),
        nameof(HairLoss),
        nameof(Pimples),
        nameof(FastFood),
        nameof(FollicleNoLeft),
        nameof(FollicleNoRight),
        nameof(EndometriumMm),
    ];
}

public sealed class PcosPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedHasPcos { get; set; }

    // Calibrated probability in [0, 1] after the sigmoid function (threshold >= 0.5 -> true).
    public float Probability { get; set; }

    // Raw linear score z = w*x + b before sigmoid (negative -> false, positive -> true).
    public float Score { get; set; }
}
