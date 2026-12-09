package use_case.save_load_model;

/**
 * A summary of the model that was loaded.
 *
 * @param fileName      the name of the file read, without its directory
 * @param architecture  the model's architecture, for example {@code "bigram"} or
 *                      {@code "transformer"}
 * @param vocabSize     the number of tokens the model knows
 * @param contextLength the most tokens the model can look at
 */
public record LoadModelOutputData(String fileName, String architecture, int vocabSize,
                                  int contextLength) {
}
