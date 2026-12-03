package use_case.generate_text;

import torch.Tensor;

/**
 * Provides the model and tokenizer operations needed to generate text.
 *
 * <p>The interactor checks the worker's interrupt flag to recognize a stop request.
 * Implementations that catch {@link InterruptedException} during prediction should
 * restore the flag so the interactor can report the stop.</p>
 */
public interface ModelGeneration {
    /**
     * Returns the model's context length.
     *
     * @return the positive maximum number of context tokens for one prediction
     */
    int getContextLength();

    /**
     * Encodes the prompt using this model's vocabulary.
     *
     * @param prompt the original prompt, including spaces and line breaks
     * @return a non-null array of token IDs in reading order, empty if the prompt yields no tokens
     * @throws GenerationException if the tokenizer cannot encode the prompt
     */
    int[] encode(String prompt) throws GenerationException;

    /**
     * Predicts one raw score for each possible next token from the supplied context.
     *
     * @param context the recent token IDs in reading order, supplied as read-only input
     * @return a non-empty vector of finite scores indexed by token ID
     * @throws GenerationException if the model cannot compute the scores
     */
    Tensor nextTokenScore(int[] context) throws GenerationException;

    /**
     * Decodes one generated token using this model's vocabulary.
     *
     * @param token the generated token ID
     * @return the non-null text of the token, including any spaces or line breaks
     * @throws GenerationException if the tokenizer cannot decode the token
     */
    String decode(int token) throws GenerationException;
}
