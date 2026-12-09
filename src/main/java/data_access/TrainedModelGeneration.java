package data_access;

import entities.CharTokenizer;
import java.util.Arrays;
import model.TrainableModel;
import torch.Tensor;
import use_case.generate_text.GenerationException;
import use_case.generate_text.ModelGeneration;

/**
 * Lets Generate Text use a trained model: encodes the prompt with the model's
 * vocabulary, runs the model, and returns the scores for the next token.
 */
public final class TrainedModelGeneration implements ModelGeneration {

    /** The model that predicts the next token. */
    private final TrainableModel model;
    /** The model's vocabulary, for encoding prompts and decoding generated tokens. */
    private final CharTokenizer tokenizer;

    /**
     * Wraps a trained model for generation.
     *
     * @param model the model; its tokenizer must be character-level
     * @throws IllegalArgumentException if the model's tokenizer is not character-level
     */
    public TrainedModelGeneration(TrainableModel model) {
        if (!"char".equals(model.tokenizer().type())) {
            throw new IllegalArgumentException("Generation supports character tokenizers, got '"
                    + model.tokenizer().type() + "'");
        }
        this.model = model;
        this.tokenizer = new CharTokenizer(model.tokenizer().tokens());
    }

    @Override
    public int getContextLength() {
        return model.config().getContextLength();
    }

    @Override
    public int[] encode(String prompt) throws GenerationException {
        try {
            return tokenizer.encode(prompt);
        } catch (IllegalArgumentException e) {
            // For example: "Character 'é' at index 12 is not in the vocabulary".
            throw new GenerationException(e.getMessage());
        }
    }

    /**
     * Runs the model on the context and returns the scores for the token after its last one.
     *
     * @param context the recent token IDs, oldest first; only the last
     *                {@link #getContextLength()} are used
     * @return one score per token ID, shape {@code [vocabSize]}
     * @throws GenerationException if the context is empty
     */
    @Override
    public Tensor nextTokenScore(int[] context) throws GenerationException {
        if (context.length == 0) {
            throw new GenerationException("Enter a prompt that produces at least one token.");
        }
        int contextLength = getContextLength();
        int[] window = context.length > contextLength
                ? Arrays.copyOfRange(context, context.length - contextLength, context.length)
                : context;
        // [window.length, vocabSize]: one row of scores per position; the last row predicts
        // what comes next.
        Tensor logits = model.forward(window).data();
        int last = window.length - 1;
        return logits.slice(0, last, last + 1).reshape(model.config().getVocabSize());
    }

    @Override
    public String decode(int token) throws GenerationException {
        try {
            return tokenizer.decode(token);
        } catch (IndexOutOfBoundsException e) {
            throw new GenerationException(e.getMessage());
        }
    }
}