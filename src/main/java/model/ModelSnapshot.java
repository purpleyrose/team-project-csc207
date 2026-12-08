package model;

import torch.Tensor;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A saved copy of a model's weights at one moment of training: the memento in the
 * Memento pattern.
 *
 * <p>A model creates a snapshot with {@link TrainableModel#saveSnapshot()} and returns to
 * it with {@link TrainableModel#restoreSnapshot(ModelSnapshot)}. Code outside this package,
 * such as the trainer that keeps the best snapshot, can hold one and hand it back, but it
 * can't read or change the weights inside, because the accessor is package-private.</p>
 *
 * <p>No weights are copied. Tensors never change after they are created (the optimizer
 * replaces a parameter's tensor instead of editing it), so holding the tensors the model
 * has right now is enough to keep this moment's weights forever.</p>
 */
public final class ModelSnapshot {

    /** Every weight tensor, by the model's parameter name, in the model's order. */
    private final Map<String, Tensor> parameters;

    /**
     * Creates a snapshot of the given weights.
     *
     * @param parameters the model's weights by name; the map is copied, the tensors are not
     */
    ModelSnapshot(Map<String, Tensor> parameters) {
        this.parameters = Collections.unmodifiableMap(new LinkedHashMap<>(parameters));
    }

    /**
     * Returns the saved weights. Only models, in this package, can read them.
     *
     * @return the weight tensors by name, unmodifiable
     */
    Map<String, Tensor> parameters() {
        return parameters;
    }
}
