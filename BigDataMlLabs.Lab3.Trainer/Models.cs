using Microsoft.ML.Data;

namespace BigDataMlLabs.Lab3;

// 8 physical sensor readings from the SKAB water-circulation testbed
// Column 0 (datetime) - skip
// Column 9 (anomaly: 0.0 = normal, 1.0 = fault) ISN'T used in training (unsupervised learning), but
// it's used afterward to evaluate how well PCA caught real faults
public sealed class SensorReading
{
    [LoadColumn(1)]
    public float Accelerometer1Rms { get; set; }

    [LoadColumn(2)]
    public float Accelerometer2Rms { get; set; }

    [LoadColumn(3)]
    public float Current { get; set; }

    [LoadColumn(4)]
    public float Pressure { get; set; }

    [LoadColumn(5)]
    public float Temperature { get; set; }

    [LoadColumn(6)]
    public float Thermocouple { get; set; }

    [LoadColumn(7)]
    public float Voltage { get; set; }

    [LoadColumn(8)]
    public float VolumeFlowRateRms { get; set; }

    // For evaluation: 0 = normal, 1 = anomaly
    [LoadColumn(9), ColumnName("Label")]
    public float AnomalyLabel { get; set; }

    public static readonly string[] FeatureColumns =
    [
        nameof(Accelerometer1Rms),
        nameof(Accelerometer2Rms),
        nameof(Current),
        nameof(Pressure),
        nameof(Temperature),
        nameof(Thermocouple),
        nameof(Voltage),
        nameof(VolumeFlowRateRms),
    ];
}

// RandomizedPca outputs:
// - PredictedLabel: true if Score exceeds the internal anomaly threshold (0.5 by default)
// - Score: distance from the learned normal PCA subspace in [0, 1] (closer to 1 = stronger anomaly)
public sealed class AnomalyPrediction
{
    [ColumnName("PredictedLabel")]
    public bool IsAnomaly { get; set; }

    public float Score { get; set; }
}
