package trainer;

import entities.CharTokenizer;
import entities.Corpus;
import entities.ModelFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Consumer;
import model.BasicModelConfig;
import model.TrainableModel;
import torch.Tensor;
import torch.autograd.Parameter;
import torch.autograd.Variable;
import torch.optim.AdamW;
import torch.optim.Optimizer;
import use_case.train_model.ModelTrainer;
import use_case.train_model.TrainModelInputData;
import use_case.train_model.TrainingListener;

/**
 * Trains a character-level language model on the corpus text.
 *
 * <p>Each step samples a batch of random windows. Every window goes through the model
 * separately, so attention in one window can never see the tokens of another, and the
 * windows run in parallel on a pool of worker threads. Each worker computes its window's
 * cross-entropy and gradients against its own private copy of the weights' leaves; the
 * trainer then adds the gradients together in window order and lets AdamW update the
 * weights. Because the gradients are always added in the same order, the result is the
 * same whether one thread or many did the work.</p>
 *
 * <p>Which model is trained is chosen when the trainer is created:
 * {@link #TRANSFORMER} uses every setting from the training form, and {@link #BIGRAM}
 * only uses the context length, batch size, step count, seed and learning rate.</p>
 *
 * <p>Training stops early, keeping the thread's interrupt flag, when the thread
 * is interrupted. That is how the Stop button works.</p>
 *
 * <p>A {@link BestModelKeeper} saves a snapshot of the weights whenever the smoothed loss
 * reaches a new low. When training ends, finished or stopped, the best snapshot is put back
 * before the model is handed on, so later steps that made the model worse are undone.</p>
 */
public class LanguageModelTrainer implements ModelTrainer {

    /** Architecture name of the transformer. */
    public static final String TRANSFORMER = "transformer";
    /** Architecture name of the bigram model. */
    public static final String BIGRAM = "bigram";
    /** Each block's feed-forward layer is this many times wider than the embedding. */
    private static final int FF_MULTIPLIER = 4;

    /** Builds the model from its settings. */
    private final ModelFactory factory;
    /** Which model to train: {@link #TRANSFORMER} or {@link #BIGRAM}. */
    private final String architecture;
    /** Receives each trained model, so it can become the active model. */
    private final Consumer<TrainableModel> onTrained;
    /** The most worker threads to use; 1 runs every window on the training thread. */
    private final int maxThreads;

    /**
     * Creates a trainer that does not hand the trained model on.
     *
     * @param factory      builds the model
     * @param architecture {@link #TRANSFORMER} or {@link #BIGRAM}
     * @throws IllegalArgumentException if the architecture is neither
     */
    public LanguageModelTrainer(ModelFactory factory, String architecture) {
        this(factory, architecture, model -> { });
    }

    /**
     * Creates a trainer that uses one worker thread per processor core.
     *
     * @param factory      builds the model
     * @param architecture {@link #TRANSFORMER} or {@link #BIGRAM}
     * @param onTrained    receives the model when training ends, including when it is stopped early
     * @throws IllegalArgumentException if the architecture is neither
     */
    public LanguageModelTrainer(ModelFactory factory, String architecture,
                                Consumer<TrainableModel> onTrained) {
        this(factory, architecture, onTrained, Runtime.getRuntime().availableProcessors());
    }

    /**
     * Creates a trainer with a set number of worker threads.
     *
     * @param factory      builds the model
     * @param architecture {@link #TRANSFORMER} or {@link #BIGRAM}
     * @param onTrained    receives the model when training ends, including when it is stopped early
     * @param maxThreads   the most worker threads to use; 1 runs every window on the training
     *                     thread
     * @throws IllegalArgumentException if the architecture is neither, or {@code maxThreads} is
     *                                  not positive
     */
    public LanguageModelTrainer(ModelFactory factory, String architecture,
                                Consumer<TrainableModel> onTrained, int maxThreads) {
        if (!TRANSFORMER.equals(architecture) && !BIGRAM.equals(architecture)) {
            throw new IllegalArgumentException("Unknown architecture '" + architecture + "'");
        }
        if (maxThreads <= 0) {
            throw new IllegalArgumentException("maxThreads must be positive, got " + maxThreads);
        }
        this.factory = factory;
        this.architecture = architecture;
        this.onTrained = onTrained;
        this.maxThreads = maxThreads;
    }

    @Override
    public float train(Corpus corpus, TrainModelInputData inputData,
                       TrainingListener trainingListener) {
        String text = corpus.getFullText();
        CharTokenizer tokenizer = CharTokenizer.fromText(text);
        int[] data = tokenizer.encode(text);
        // A window plus its last target must fit in the text.
        int contextLength = Math.min(inputData.getContextLength(), data.length - 1);

        BasicModelConfig config = configFor(tokenizer.tokens().size(), contextLength, inputData);
        TrainableModel model =
                (TrainableModel) factory.create(config, tokenizer, inputData.getSeed());
        List<Parameter> parameters = model.trainableParameters();
        Optimizer optimizer = new AdamW(parameters, inputData.getLearningRate(), 0f);
        BatchSampler sampler = new BatchSampler(
                data, inputData.getBatchSize(), contextLength, inputData.getSeed());

        int threads = Math.min(maxThreads, inputData.getBatchSize());
        ExecutorService pool = threads > 1
                ? Executors.newFixedThreadPool(threads, LanguageModelTrainer::worker)
                : null;
        int totalSteps = inputData.getTrainingSteps();
        BestModelKeeper keeper = new BestModelKeeper();
        float loss;
        try {
            for (int step = 1; step <= totalSteps; step++) {
                if (Thread.currentThread().isInterrupted()) {
                    break;
                }
                try {
                    loss = trainingStep(
                            model, parameters, sampler.next(), contextLength, optimizer, pool);
                } catch (InterruptedException e) {
                    // Stop was pressed while the workers were running: keep the flag for the
                    // interactor.
                    Thread.currentThread().interrupt();
                    break;
                }
                keeper.record(model, step, loss);
                trainingListener.onStep(step, totalSteps, loss);
            }
        } finally {
            if (pool != null) {
                pool.shutdownNow();
            }
        }
        keeper.restoreBest(model);
        onTrained.accept(model);
        return keeper.keptStepLoss();
    }

    /**
     * Builds the settings of the model to train.
     *
     * @param vocabSize     number of distinct tokens in the text
     * @param contextLength tokens per window
     * @param inputData     the training form's settings
     * @return the settings
     */
    private BasicModelConfig configFor(int vocabSize, int contextLength,
                                       TrainModelInputData inputData) {
        if (BIGRAM.equals(architecture)) {
            return BasicModelConfig.bigram(vocabSize, contextLength);
        }
        int modelDim = inputData.getEmbeddingSize();
        return BasicModelConfig.transformer(vocabSize, contextLength, modelDim,
                inputData.getLayers(), inputData.getHeads(), FF_MULTIPLIER * modelDim);
    }

    /**
     * Runs one training step: computes every window's loss and gradients (in parallel when
     * a pool is given), adds the gradients together in window order, and updates the weights.
     *
     * @param model         the model being trained
     * @param parameters    the model's trainable parameters, in a fixed order
     * @param batch         the windows, laid end to end
     * @param contextLength tokens per window
     * @param optimizer     updates the weights
     * @param pool          worker threads, or {@code null} to run every window on this thread
     * @return the mean cross-entropy over the windows
     * @throws InterruptedException if this thread is interrupted while waiting for the workers
     */
    static float trainingStep(TrainableModel model, List<Parameter> parameters, Batch batch,
                              int contextLength, Optimizer optimizer, ExecutorService pool)
            throws InterruptedException {
        int[] inputs = batch.inputs();
        int[] targets = batch.targets();
        int windows = inputs.length / contextLength;
        float scale = 1f / windows;

        List<Callable<WindowResult>> tasks = new ArrayList<>();
        for (int w = 0; w < windows; w++) {
            int from = w * contextLength;
            int to = from + contextLength;
            int[] windowInputs = Arrays.copyOfRange(inputs, from, to);
            int[] windowTargets = Arrays.copyOfRange(targets, from, to);
            tasks.add(() -> runWindow(model, parameters, windowInputs, windowTargets, scale));
        }
        List<WindowResult> results = pool == null ? runHere(tasks) : runOnPool(tasks, pool);

        optimizer.zeroGrad();
        float loss = 0f;
        for (WindowResult result : results) {
            loss += result.loss();
            for (int i = 0; i < parameters.size(); i++) {
                Tensor gradient = result.gradients()[i];
                if (gradient != null) {
                    parameters.get(i).addGrad(gradient);
                }
            }
        }
        optimizer.step();
        return loss;
    }

    /**
     * Computes one window's share of the loss and its gradients, using private leaves so
     * that other threads' windows can't touch this window's gradients.
     *
     * @param model      the model being trained
     * @param parameters the model's trainable parameters
     * @param inputs     the window's token IDs
     * @param targets    the token that follows each input
     * @param scale      what this window's loss counts for: 1 / number of windows
     * @return the scaled loss and one gradient per parameter ({@code null} where a parameter got
     *         none)
     */
    private static WindowResult runWindow(TrainableModel model, List<Parameter> parameters,
                                          int[] inputs, int[] targets, float scale) {
        Variable[] leaves = new Variable[parameters.size()];
        try {
            for (int i = 0; i < leaves.length; i++) {
                leaves[i] = parameters.get(i).bindWorkerLeaf();
            }
            Variable windowLoss = Variable.crossEntropy(model.forward(inputs), targets).mul(scale);
            windowLoss.backward();
            Tensor[] gradients = new Tensor[leaves.length];
            for (int i = 0; i < leaves.length; i++) {
                gradients[i] = leaves[i].grad();
            }
            return new WindowResult(windowLoss.item(), gradients);
        } finally {
            for (Parameter parameter : parameters) {
                parameter.unbindWorkerLeaf();
            }
        }
    }

    /**
     * Runs the windows one after another on this thread.
     *
     * @param tasks one task per window
     * @return the results, in window order
     */
    private static List<WindowResult> runHere(List<Callable<WindowResult>> tasks) {
        List<WindowResult> results = new ArrayList<>();
        for (Callable<WindowResult> task : tasks) {
            try {
                results.add(task.call());
            } catch (RuntimeException e) {
                throw e;
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        }
        return results;
    }

    /**
     * Runs the windows on the worker threads and waits for all of them.
     *
     * @param tasks one task per window
     * @param pool  the worker threads
     * @return the results, in window order
     * @throws InterruptedException if this thread is interrupted while waiting
     */
    private static List<WindowResult> runOnPool(List<Callable<WindowResult>> tasks,
                                                ExecutorService pool)
            throws InterruptedException {
        List<WindowResult> results = new ArrayList<>();
        for (Future<WindowResult> future : pool.invokeAll(tasks)) {
            try {
                results.add(future.get());
            } catch (ExecutionException e) {
                Throwable cause = e.getCause();
                if (cause instanceof RuntimeException runtime) {
                    throw runtime;
                }
                throw new IllegalStateException(cause);
            }
        }
        return results;
    }

    /**
     * Creates a worker thread. Workers are daemons, so they never keep the app running.
     *
     * @param task what the thread runs
     * @return the thread
     */
    private static Thread worker(Runnable task) {
        Thread thread = new Thread(task, "training-worker");
        thread.setDaemon(true);
        return thread;
    }

    /**
     * One window's contribution to a training step.
     *
     * @param loss      the window's cross-entropy, already divided by the number of windows
     * @param gradients one gradient per trainable parameter, in parameter order; {@code null}
     *                  where none
     */
    record WindowResult(float loss, Tensor[] gradients) {
    }
}
