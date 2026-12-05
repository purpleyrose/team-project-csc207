package model;

import entities.Model;
import torch.autograd.Variable;
import torch.autograd.Parameter;

import java.util.List;

/**
 * A {@link Model} that can be trained with autograd. Kept separate from
 * {@code Model} so the entity layer doesn't depend on the autograd engine.
 */
public interface TrainableModel extends Model {
    /**
     * Runs the model on a sequence of token IDs.
     *
     * @param tokens the input token IDs, each in {@code [0, vocabSize)}
     * @return the logits, shaped {@code [tokens.length, vocabSize]}; row {@code i}
     *         scores every possible token that could come after {@code tokens[i]}
     */
    Variable forward(int[] tokens);

    /**
     * Returns the learnable weights, for the optimizer to update in place.
     * Unlike {@link #parameters()}, these keep their gradients.
     *
     * @return the trainable parameters, in the same order on every call
     */
    List<Parameter> trainableParameters();
}
