namespace BigDataMlLabs;

// Finds the solution root so Datasets/ and Models/ work anywhere the same way.
internal static class SolutionPaths
{
    private const string SolutionFileName = "BigDataMlLabs.slnx";
    private static readonly string Root = FindSolutionRoot();

    public static string GetDatasetPath(string labFolder, string fileName) =>
        Path.Combine(Root, "Datasets", labFolder, fileName);

    public static string GetModelPath(string fileName, bool ensureDirectory = false)
    {
        var modelsDir = Path.Combine(Root, "Models");
        if (ensureDirectory)
        {
            Directory.CreateDirectory(modelsDir);
        }

        return Path.Combine(modelsDir, fileName);
    }

    private static string FindSolutionRoot()
    {
        var current = new DirectoryInfo(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, SolutionFileName)))
            {
                return current.FullName;
            }

            current = current.Parent;
        }

        throw new DirectoryNotFoundException(
            $"Could not find solution root ({SolutionFileName}) above '{AppContext.BaseDirectory}'.");
    }
}
