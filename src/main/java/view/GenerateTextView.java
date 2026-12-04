package view;

import interface_adapter.generate_text.GenerateTextController;
import interface_adapter.generate_text.GenerateTextState;
import interface_adapter.generate_text.GenerateTextStatus;
import interface_adapter.generate_text.GenerateTextViewModel;
import use_case.export_text.ExportDestination;
import use_case.export_text.GeneratedTextWriter;

import javax.swing.BorderFactory;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridLayout;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.File;
import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Locale;

/**
 * The Generate tab accepts a prompt, token limit and temperature. The write speed
 * controls how many decoded tokens the view aims to reveal per second. Stop keeps
 * the text already visible, including when the worker has finished and the
 * display timer still has tokens to reveal.
 *
 * <p>Save Output captures the continuation visible when the user clicks the button.
 * A stopped or failed run can be saved if the output area contains text.</p>
 *
 * <p>Construct and wire the panel on Swing's event dispatch thread. The presenter
 * updates the shared {@link GenerateTextViewModel} on the generation thread.
 * The view captures each update there and schedules widget changes on the event
 * dispatch thread. File writes run on a virtual thread and report their outcome
 * on the event dispatch thread.</p>
 *
 * @serial exclude
 */
public class GenerateTextView extends JPanel {
    /** Preferred width of the prompt and settings card, in pixels. */
    private static final int FORM_WIDTH = 380;
    /** Initial display rate, in decoded tokens per second. */
    private static final int DEFAULT_WRITE_SPEED = 10;

    /** Generation state shared with the presenter. */
    private final GenerateTextViewModel viewModel;
    /** The controller called by the Generate and Stop buttons. */
    private GenerateTextController controller;

    /** Multiline prompt whose whitespace is passed through to the controller. */
    private final JTextArea promptArea = new JTextArea(6, 20);
    /** Read-only continuation displayed so far. */
    private final JTextArea outputArea = new JTextArea();
    /** Maximum number of new tokens requested from the model. */
    private final JTextField maxTokensField = Theme.field("100");
    /** Sampling temperature for the current request. */
    private final JTextField temperatureField = Theme.field("1.0");
    /** Display rate entered by the user, in tokens per second. */
    private final JTextField writeSpeedField = Theme.field(Integer.toString(DEFAULT_WRITE_SPEED));
    /** Starts generation when a controller is connected and the form is ready. */
    private final FlatButton generateButton = new FlatButton("Generate", true);
    /** Stops the worker or the remaining display of a completed request. */
    private final FlatButton stopButton = new FlatButton("Stop", false);

    /** Opens the destination chooser for the displayed continuation. */
    private final FlatButton saveOutputButton = new FlatButton("Save Output", false);
    /** Writer for Save Output, or {@code null} when export is unavailable. */
    private final GeneratedTextWriter outputWriter;
    /** True from the start of a file write until the Swing thread handles its outcome. */
    private boolean savingOutput;
    /** Window whose close request is waiting for a save, or {@code null} if none is pending. */
    private JFrame closeAfterSave;

    /** Human-readable generation status in the output header. */
    private final JLabel statusLabel = new JLabel();
    /** Rounded background coloured for the displayed status. */
    private final RoundedPanel statusPill =
            new RoundedPanel(new BorderLayout(), Theme.BACKGROUND, null, 13);
    /** Message from form validation or a failed generation request. */
    private final JLabel errorLabel = new JLabel();
    /** Banner shown while there is an error message to display. */
    private final RoundedPanel errorBanner =
            new RoundedPanel(new BorderLayout(), Theme.DANGER_SOFT, null, Theme.CONTROL_RADIUS);

    /** UTF-16 offset of the next token in the accumulated text, tracked on the notifying thread. */
    private int receivedLength;
    /** Decoded tokens awaiting display, in arrival order. Accessed on the Swing thread. */
    private final Deque<String> pendingTokens = new ArrayDeque<>();
    /** Swing timer that appends queued tokens at the request's display rate. */
    private final Timer writeTimer = new Timer(1000 / DEFAULT_WRITE_SPEED, e -> displayTokens());
    /** Maximum tokens appended per timer tick, allowing high rates with fewer repaints. */
    private int tokensPerTick = 1;
    /** Run status tracked by the view. A completed run shows Done once its display queue drains. */
    private GenerateTextStatus latestStatus;
    /** True while the view waits for the interrupted worker's final update. */
    private boolean waitingForStop;

    /** Creates a standalone preview with its own view model and its action buttons disabled. */
    public GenerateTextView() {
        this(new GenerateTextViewModel());
    }

    /**
     * Displays the view model's current output and status and subscribes to future updates.
     * Save Output stays disabled for this constructor.
     *
     * @param viewModel the view model updated by the Generate Text presenter
     * @throws NullPointerException if the view model is null
     */
    public GenerateTextView(GenerateTextViewModel viewModel) {
        this(viewModel, null);
    }

    /**
     * Displays the current output and status, subscribes to updates and connects Save Output
     * to the supplied writer.
     *
     * @param viewModel the view model updated by the Generate Text presenter
     * @param outputWriter the writer for the displayed text, or {@code null} to disable export
     * @throws NullPointerException if the view model is null
     */
    public GenerateTextView(GenerateTextViewModel viewModel, GeneratedTextWriter outputWriter) {
        super(new BorderLayout(24, 0));
        this.viewModel = viewModel;
        this.outputWriter = outputWriter;
        setBackground(Theme.BACKGROUND);
        setBorder(BorderFactory.createEmptyBorder(24, 24, 24, 24));

        RoundedPanel form = card();
        form.add(heading("Prompt", promptArea), BorderLayout.NORTH);
        form.add(textScroll(promptArea), BorderLayout.CENTER);
        form.add(buildControls(), BorderLayout.SOUTH);
        form.setPreferredSize(new Dimension(FORM_WIDTH, form.getPreferredSize().height));
        add(form, BorderLayout.WEST);

        outputArea.setEditable(false);
        RoundedPanel output = card();
        output.add(buildOutputHeader(), BorderLayout.NORTH);
        output.add(textScroll(outputArea), BorderLayout.CENTER);
        JPanel footer = new JPanel(new FlowLayout(FlowLayout.TRAILING, 0, 0));
        footer.setOpaque(false);
        footer.add(saveOutputButton);
        output.add(footer, BorderLayout.SOUTH);
        saveOutputButton.addActionListener(e -> onSaveOutput());
        add(output, BorderLayout.CENTER);

        generateButton.addActionListener(e -> onGenerate());
        GenerateTextState state = viewModel.getState();
        String initialText = state.getGeneratedText();
        receivedLength = initialText.length();
        outputArea.setText(initialText);
        latestStatus = state.getStatus();
        renderStatus(latestStatus);
        showError(state.getErrorMessage());
        viewModel.addListener(this::stateChanged);

        stopButton.addActionListener(e -> onStop());
    }

    /**
     * Connects the Generate and Stop buttons to the use case.
     *
     * @param controller the controller the buttons call, or {@code null} to disconnect it
     */
    public void setGenerateTextController(GenerateTextController controller) {
        this.controller = controller;
        updateButtons();
    }

    /**
     * Installs the window's close handler. A close request during a save waits for the
     * write to finish. Success closes the window and failure leaves it open for a retry.
     * At other times a close request disposes of the window immediately.
     *
     * @param frame the application window containing this view
     */
    public void configureWindowClose(JFrame frame) {
        frame.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);
        frame.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosing(WindowEvent event) {
                if (savingOutput) {
                    closeAfterSave = frame;
                } else {
                    frame.dispose();
                }
            }
        });
    }

    /** Stops active generation or queued token display when the panel leaves the display hierarchy. */
    @Override
    public void removeNotify() {
        if (latestStatus == GenerateTextStatus.RUNNING || !pendingTokens.isEmpty()) {
            onStop();
        }
        super.removeNotify();
    }

    /**
     * Identifies this screen in the application's card layout.
     *
     * @return the view name
     */
    public String getViewName() {
        return "Generate";
    }

    /**
     * Creates a padded card using the same surface and border as the Train tab.
     *
     * @return an empty card with a border layout
     */
    private static RoundedPanel card() {
        RoundedPanel card = new RoundedPanel(new BorderLayout(0, 12),
                Theme.SURFACE, Theme.BORDER, Theme.CARD_RADIUS);
        card.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        return card;
    }

    /**
     * Associates a card heading with the text area it labels.
     *
     * @param title the visible heading
     * @param area the prompt or output area
     * @return the styled heading
     */
    private static JLabel heading(String title, JTextArea area) {
        JLabel label = Theme.title(title);
        label.setLabelFor(area);
        return label;
    }

    /**
     * Applies the shared text style and enables word wrapping and scrolling.
     *
     * @param area the text area to configure
     * @return the scroll pane containing the area
     */
    private static JScrollPane textScroll(JTextArea area) {
        area.setFont(Theme.sans(Font.PLAIN, 14f));
        area.setForeground(Theme.INK);
        area.setBackground(Theme.SURFACE);
        area.setLineWrap(true);
        area.setWrapStyleWord(true);
        JScrollPane scroll = new JScrollPane(area);
        scroll.setBackground(Theme.SURFACE);
        scroll.setBorder(Theme.inputBorder(Theme.BORDER));
        return scroll;
    }

    /**
     * Arranges the token limit, temperature, write speed and the Generate and Stop buttons below the prompt.
     *
     * @return the settings panel for the prompt card
     */
    private JPanel buildControls() {
        JPanel settings = new JPanel(new GridLayout(1, 2, 12, 0));
        settings.setOpaque(false);
        settings.add(labeledField("Maximum new tokens", maxTokensField));
        settings.add(labeledField("Temperature", temperatureField));

        JPanel controls = new JPanel(new BorderLayout(0, 12));
        controls.setOpaque(false);
        controls.add(settings, BorderLayout.NORTH);
        controls.add(labeledField("Write speed (tokens per second)", writeSpeedField), BorderLayout.CENTER);
        JPanel buttons = new JPanel(new GridLayout(1, 2, 12, 0));
        buttons.setOpaque(false);
        buttons.add(stopButton);
        buttons.add(generateButton);
        controls.add(buttons, BorderLayout.SOUTH);
        return controls;
    }

    /**
     * Places a caption above a field and associates the label with that input.
     *
     * @param caption the visible field name
     * @param field the input being labelled
     * @return the caption and field as one panel
     */
    private static JPanel labeledField(String caption, JTextField field) {
        JLabel label = Theme.caption(caption);
        label.setLabelFor(field);
        JPanel panel = new JPanel(new BorderLayout(0, 6));
        panel.setOpaque(false);
        panel.add(label, BorderLayout.NORTH);
        panel.add(field, BorderLayout.CENTER);
        return panel;
    }

    /**
     * Builds the output heading with its status indicator and error banner.
     *
     * @return the header displayed above the generated text
     */
    private JPanel buildOutputHeader() {
        statusLabel.setFont(Theme.sans(Font.BOLD, 12f));
        statusLabel.setBorder(BorderFactory.createEmptyBorder(5, 12, 5, 12));
        statusPill.add(statusLabel);
        JPanel row = new JPanel(new BorderLayout());
        row.setOpaque(false);
        row.add(heading("Generated text", outputArea), BorderLayout.WEST);
        row.add(statusPill, BorderLayout.EAST);

        errorLabel.setFont(Theme.sans(Font.PLAIN, 13f));
        errorLabel.setForeground(Theme.DANGER);
        errorBanner.setBorder(BorderFactory.createEmptyBorder(10, 14, 10, 14));
        errorBanner.add(errorLabel);
        JPanel header = new JPanel(new BorderLayout(0, 12));
        header.setOpaque(false);
        header.add(row, BorderLayout.NORTH);
        header.add(errorBanner, BorderLayout.CENTER);
        return header;
    }

    /**
     * Reads the form, configures display pacing and submits the prompt exactly as entered.
     * An unreadable number or a write speed below one leaves the current output
     * visible. If the previous worker is still finishing, the view restores the
     * text that was visible before the click and shows a retry message.
     */
    private void onGenerate() {
        int maxTokens;
        float temperature;
        int writeSpeed;
        try {
            maxTokens = parseInt(maxTokensField, "Maximum new tokens");
            temperature = parseTemperature();
            writeSpeed = parseInt(writeSpeedField, "Write speed");
            if (writeSpeed < 1) {
                throw new IllegalArgumentException("Write speed must be at least 1 token per second.");
            }
        } catch (IllegalArgumentException error) {
            showError(error.getMessage());
            return;
        }

        // At high rates display several tokens per tick to keep the event queue responsive.
        tokensPerTick = 1 + (writeSpeed - 1) / 60;
        int delay = (int) Math.round(1000.0 * tokensPerTick / writeSpeed);
        writeTimer.setDelay(delay);
        writeTimer.setInitialDelay(delay);

        GenerateTextState state = viewModel.getState();
        String previousOutput = outputArea.getText();
        state.startGeneration();
        viewModel.fireStateChange();
        if (!controller.execute(promptArea.getText(), maxTokens, temperature)) {
            // A previous worker can still be returning after its final callback.
            state.appendText(previousOutput);
            state.failGeneration("The previous request is still finishing. Try again.");
            viewModel.fireStateChange();
        }
    }

    /**
     * Freezes the visible text and discards tokens waiting for display.
     * If the worker has reported success or the controller is disconnected, the
     * view shows Stopped immediately. Otherwise it requests an interrupt and
     * shows Stopping until the worker's final update reaches the Swing thread.
     */
    private void onStop() {
        if (latestStatus == GenerateTextStatus.DONE || controller == null) {
            applyState(GenerateTextStatus.STOPPED, "", "");
            return;
        }

        waitingForStop = true;
        writeTimer.stop();
        pendingTokens.clear();
        updateButtons();
        setStatusPill("Stopping", Theme.INK, Theme.BACKGROUND);
        controller.stop();
    }

    /**
     * Captures the displayed text before opening the chooser. If the user selects
     * a destination, starts the file write on a virtual thread.
     */
    private void onSaveOutput() {
        String displayedText = outputArea.getText();
        ExportDestination destination = chooseOutputFile();
        if (destination == null) {
            return;
        }

        savingOutput = true;
        updateButtons();
        Thread.startVirtualThread(() -> {
            try {
                outputWriter.write(destination, displayedText);
            } catch (IOException | RuntimeException error) {
                String detail = error instanceof FileAlreadyExistsException && !destination.overwriteApproved()
                        ? "A file with this name now exists. Choose another name or confirm replacement."
                        : error.getMessage();
                String message = "Could not save " + destination.path().getFileName() + ".";
                String failure = detail == null ? message : message + "\n" + detail;
                SwingUtilities.invokeLater(() -> finishSave(failure));
                return;
            }
            SwingUtilities.invokeLater(() -> finishSave(null));
        });
    }

    /**
     * Restores the buttons on the Swing thread and honours a pending close request
     * if the write succeeded. A failed write leaves the output available for a retry.
     *
     * @param failure the message to display, or {@code null} when the write succeeded
     */
    private void finishSave(String failure) {
        JFrame window = closeAfterSave;
        closeAfterSave = null;
        savingOutput = false;
        updateButtons();
        if (failure != null) {
            showSaveError(failure);
        } else if (window != null) {
            window.dispose();
        }
    }

    /**
     * Shows the save failure in a dialog over the Generate tab.
     *
     * @param message the file name and any detail supplied by the writer
     */
    void showSaveError(String message) {
        JOptionPane.showMessageDialog(this, message, "Save Output", JOptionPane.ERROR_MESSAGE);
    }

    /**
     * Prompts for a text file, appending {@code .txt} if the name does not already
     * end with that extension in any letter case. If the resulting path exists,
     * asks the user to confirm replacement.
     *
     * @return the selected destination, or {@code null} if the user cancels or declines replacement
     */
    ExportDestination chooseOutputFile() {
        JFileChooser chooser = new JFileChooser();
        chooser.setDialogTitle("Save generated text");
        chooser.setFileFilter(new FileNameExtensionFilter("Text files (*.txt)", "txt"));
        chooser.setSelectedFile(new File("generated.txt"));
        if (chooser.showSaveDialog(this) != JFileChooser.APPROVE_OPTION) {
            return null;
        }

        File file = chooser.getSelectedFile();
        if (!file.getName().toLowerCase(Locale.ROOT).endsWith(".txt")) {
            file = new File(file.getParentFile(), file.getName() + ".txt");
        }
        Path path = file.toPath();
        if (!Files.exists(path, LinkOption.NOFOLLOW_LINKS)) {
            return ExportDestination.newFile(path);
        }
        int answer = JOptionPane.showConfirmDialog(this, "Replace " + file.getName() + "?",
                "Save Output", JOptionPane.YES_NO_OPTION);
        return answer == JOptionPane.YES_OPTION ? ExportDestination.confirmedOverwrite(path) : null;
    }

    /**
     * Reads a whole number after trimming surrounding whitespace.
     *
     * @param field the input to read
     * @param name the field name to include in a validation message
     * @return the parsed integer
     * @throws IllegalArgumentException if the input cannot be represented as an {@code int}
     */
    private static int parseInt(JTextField field, String name) {
        try {
            return Integer.parseInt(field.getText().trim());
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException(name + " must be a whole number.");
        }
    }

    /**
     * Reads a finite sampling temperature. The use case checks that it is positive.
     *
     * @return the parsed temperature
     * @throws IllegalArgumentException if the input is malformed, infinite or NaN
     */
    private float parseTemperature() {
        float value;
        try {
            value = Float.parseFloat(temperatureField.getText().trim());
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException("Temperature must be a number.");
        }
        if (!Float.isFinite(value)) {
            throw new IllegalArgumentException("Temperature must be a finite number.");
        }
        return value;
    }

    /**
     * Captures the status, message and text on the thread that fired the view model update.
     * On a progress update, the state holds all text received so far. The suffix
     * starting at {@link #receivedLength} is the new piece to queue on the Swing thread.
     */
    private void stateChanged() {
        GenerateTextState state = viewModel.getState();
        GenerateTextStatus status = state.getStatus();
        String text = state.getGeneratedText();
        String error = state.getErrorMessage();
        // Progress callbacks carry the entire continuation. Queue only the new token.
        Runnable render;
        if (status == GenerateTextStatus.RUNNING && !text.isEmpty()) {
            String token = text.substring(receivedLength);
            render = () -> queueToken(token);
        } else {
            render = () -> applyState(status, text, error);
        }
        receivedLength = text.length();
        if (SwingUtilities.isEventDispatchThread()) {
            render.run();
        } else {
            SwingUtilities.invokeLater(render);
        }
    }

    /**
     * Queues one decoded piece for the timer. Pieces arriving while the view
     * waits for a stop request to finish are discarded.
     *
     * @param token the text of one token, including any spaces or line breaks
     */
    private void queueToken(String token) {
        if (waitingForStop) {
            return;
        }
        pendingTokens.addLast(token);
        if (!writeTimer.isRunning()) {
            writeTimer.start();
        }
    }

    /**
     * Applies a generation update on the Swing thread. Success shows Done after the
     * last queued token is visible. Failure shows the error and all text received.
     *
     * <p>After a Stop click, the next final update shows Stopped and preserves
     * the text visible at the click, even if the worker reported success or failure.
     * A stopped update received directly also preserves the visible text.</p>
     *
     * @param status the generation status captured by the listener
     * @param text the full continuation at the time of the update
     * @param error the message to display for a failed request
     */
    private void applyState(GenerateTextStatus status, String text, String error) {
        if (waitingForStop) {
            if (status == GenerateTextStatus.RUNNING) {
                return;
            }
            waitingForStop = false;
            status = GenerateTextStatus.STOPPED;
            error = "";
        }
        latestStatus = status;
        if (status == GenerateTextStatus.DONE) {
            if (pendingTokens.isEmpty()) {
                renderStatus(status);
            }
            return; // Otherwise displayTokens marks the run done after the last token.
        }
        writeTimer.stop();
        pendingTokens.clear();
        if (status != GenerateTextStatus.STOPPED) {
            outputArea.setText(text);
        }
        renderStatus(status);
        showError(error);
    }

    /**
     * Appends one timer tick's batch in token order and scrolls to the end.
     * When the last batch of a completed run is visible, the form becomes available again.
     */
    private void displayTokens() {
        StringBuilder batch = new StringBuilder();
        for (int i = 0; i < tokensPerTick && !pendingTokens.isEmpty(); i++) {
            batch.append(pendingTokens.removeFirst());
        }
        if (batch.length() > 0) {
            outputArea.append(batch.toString());
            outputArea.setCaretPosition(outputArea.getDocument().getLength());
        }
        if (pendingTokens.isEmpty()) {
            writeTimer.stop();
            if (latestStatus == GenerateTextStatus.DONE) {
                renderStatus(latestStatus);
            }
        }
    }

    /**
     * Updates the status indicator and enables the form when another request can be entered.
     *
     * @param status the status to display
     */
    private void renderStatus(GenerateTextStatus status) {
        boolean editable = status != GenerateTextStatus.RUNNING;
        promptArea.setEditable(editable);
        maxTokensField.setEnabled(editable);
        temperatureField.setEnabled(editable);
        writeSpeedField.setEnabled(editable);
        updateButtons();
        switch (status) {
            case RUNNING:
                setStatusPill("Running", Theme.ACCENT, Theme.ACCENT_SOFT);
                break;
            case DONE:
                setStatusPill("Done", Theme.SUCCESS, Theme.SUCCESS_SOFT);
                break;
            case STOPPED:
                setStatusPill("Stopped", Theme.INK, Theme.BACKGROUND);
                break;
            case FAILED:
                setStatusPill("Failed", Theme.DANGER, Theme.DANGER_SOFT);
                break;
            default:
                setStatusPill("Idle", Theme.MUTED, Theme.BACKGROUND);
        }
    }

    /**
     * Enables Stop during generation or token display until a stop is requested.
     * Once both finish, Generate is available with a controller and Save Output
     * with a writer and nonempty output. Both stay disabled during a save.
     */
    private void updateButtons() {
        boolean running = latestStatus == GenerateTextStatus.RUNNING
                || (latestStatus == GenerateTextStatus.DONE && !pendingTokens.isEmpty());

        generateButton.setEnabled(controller != null && !running && !savingOutput);
        stopButton.setEnabled(controller != null && running && !waitingForStop);
        saveOutputButton.setText(savingOutput ? "Saving…" : "Save Output");
        saveOutputButton.setEnabled(outputWriter != null && !running && !savingOutput
                && outputArea.getDocument().getLength() > 0);
    }

    /**
     * Applies the label and colours for a generation status.
     *
     * @param text the status label
     * @param foreground the label's text colour
     * @param background the fill colour of the rounded indicator
     */
    private void setStatusPill(String text, Color foreground, Color background) {
        statusLabel.setText(text);
        statusLabel.setForeground(foreground);
        statusPill.setColors(background, null);
    }

    /**
     * Updates the error banner after a form check or generation callback.
     *
     * @param message the message to display, or {@code null} or an empty string to hide the banner
     */
    private void showError(String message) {
        errorLabel.setText(message);
        errorBanner.setVisible(message != null && !message.isEmpty());
    }
}
