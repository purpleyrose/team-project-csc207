package view;

import interface_adapter.save_load_model.SaveLoadModelController;
import interface_adapter.save_load_model.SaveLoadModelState;
import interface_adapter.save_load_model.SaveLoadModelStatus;
import interface_adapter.save_load_model.SaveLoadModelViewModel;
import java.awt.FlowLayout;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Locale;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import javax.swing.filechooser.FileNameExtensionFilter;

/**
 * The Save Model and Load Model buttons, with a one-line status. It sits in the top bar,
 * so it works from every screen.
 *
 * <p>Save Model asks for a destination, adds {@code .tgsw} when the name lacks it, and
 * confirms before replacing a file. Load Model asks for a {@code .tgsw} file. Both
 * buttons are disabled while a request runs. Results arrive from the view model on the
 * controller's worker thread and are shown on the Swing thread.</p>
 */
public class ModelFilePanel extends JPanel {

    /** The extension of model files, without the dot. */
    static final String EXTENSION = "tgsw";

    /** Starts a save. */
    private final FlatButton saveButton = new FlatButton("Save Model", false);
    /** Starts a load. */
    private final FlatButton loadButton = new FlatButton("Load Model", false);
    /** The outcome of the last request, or what is running. */
    private final JLabel status = Theme.caption("");

    /** The result of the latest request. */
    private final SaveLoadModelViewModel viewModel;
    /** Runs requests; {@code null} until {@link #setController} is called. */
    private SaveLoadModelController controller;
    /** Whether a request started here has not reported back yet. */
    private boolean busy;

    /**
     * Creates the panel. Its buttons stay disabled until a controller is set.
     *
     * @param viewModel where save and load results are published
     */
    public ModelFilePanel(SaveLoadModelViewModel viewModel) {
        super(new FlowLayout(FlowLayout.TRAILING, 8, 8));
        this.viewModel = viewModel;
        setOpaque(false);
        saveButton.setToolTipText("Save the active model to a ." + EXTENSION + " file");
        loadButton.setToolTipText("Load a ." + EXTENSION + " model and use it from now on");
        saveButton.addActionListener(_ -> startSave());
        loadButton.addActionListener(_ -> startLoad());
        add(status);
        add(saveButton);
        add(loadButton);
        viewModel.addListener(() -> SwingUtilities.invokeLater(this::finishRequest));
        updateButtons();
    }

    /**
     * Connects the buttons to the Save and Load Model use cases.
     *
     * @param controller the controller that runs requests
     */
    public void setController(SaveLoadModelController controller) {
        this.controller = controller;
        updateButtons();
    }

    /** Asks for a destination and starts saving to it. */
    private void startSave() {
        Path path = chooseSaveFile();
        if (path != null && controller.save(path)) {
            showRunning("Saving " + path.getFileName() + "…");
        }
    }

    /** Asks for a model file and starts loading it. */
    private void startLoad() {
        Path path = chooseLoadFile();
        if (path != null && controller.load(path)) {
            showRunning("Loading " + path.getFileName() + "…");
        }
    }

    /**
     * Disables both buttons and shows what is running.
     *
     * @param message the text to show
     */
    private void showRunning(String message) {
        busy = true;
        status.setForeground(Theme.MUTED);
        status.setText(message);
        updateButtons();
    }

    /** Shows the latest result and enables the buttons again. Runs on the Swing thread. */
    private void finishRequest() {
        busy = false;
        SaveLoadModelState state = viewModel.getState();
        String message = state.message();
        int lineBreak = message.indexOf('\n');
        status.setText(lineBreak < 0 ? message : message.substring(0, lineBreak));
        status.setToolTipText(message.isEmpty() ? null : message);
        status.setForeground(state.status() == SaveLoadModelStatus.FAILED
                ? Theme.DANGER : Theme.SUCCESS);
        updateButtons();
        if (state.status() == SaveLoadModelStatus.FAILED) {
            showError(message);
        }
    }

    /** Enables the buttons when a controller is set and no request is running. */
    private void updateButtons() {
        boolean ready = controller != null && !busy;
        saveButton.setEnabled(ready);
        loadButton.setEnabled(ready);
    }

    /**
     * Shows a failed save or load in a dialog, since its reason may span several lines.
     *
     * @param message the failure to show
     */
    void showError(String message) {
        JOptionPane.showMessageDialog(this, message, "Model file", JOptionPane.ERROR_MESSAGE);
    }

    /**
     * Prompts for where to save the model, adding {@code .tgsw} if the name does not
     * already end with it in any letter case. If that file exists, asks before replacing it.
     *
     * @return the destination, or {@code null} if the user cancels or declines replacement
     */
    Path chooseSaveFile() {
        JFileChooser chooser = modelFileChooser("Save model");
        chooser.setSelectedFile(new File("model." + EXTENSION));
        if (chooser.showSaveDialog(this) != JFileChooser.APPROVE_OPTION) {
            return null;
        }
        Path path = withExtension(chooser.getSelectedFile());
        if (!Files.exists(path, LinkOption.NOFOLLOW_LINKS)) {
            return path;
        }
        int answer = JOptionPane.showConfirmDialog(this, "Replace " + path.getFileName() + "?",
                "Save Model", JOptionPane.YES_NO_OPTION);
        return answer == JOptionPane.YES_OPTION ? path : null;
    }

    /**
     * Prompts for a model file to load.
     *
     * @return the chosen file, or {@code null} if the user cancels
     */
    Path chooseLoadFile() {
        JFileChooser chooser = modelFileChooser("Load model");
        if (chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION) {
            return null;
        }
        return chooser.getSelectedFile().toPath();
    }

    /**
     * Creates a file chooser that shows {@code .tgsw} files.
     *
     * @param title the dialog title
     * @return the chooser
     */
    private static JFileChooser modelFileChooser(String title) {
        JFileChooser chooser = new JFileChooser();
        chooser.setDialogTitle(title);
        chooser.setFileFilter(new FileNameExtensionFilter(
                "Model files (*." + EXTENSION + ")", EXTENSION));
        return chooser;
    }

    /**
     * Adds {@code .tgsw} to a file name that does not already end with it in any letter case.
     *
     * @param file the file the user chose
     * @return its path, with the extension added if needed
     */
    static Path withExtension(File file) {
        String name = file.getName();
        if (name.toLowerCase(Locale.ROOT).endsWith("." + EXTENSION)) {
            return file.toPath();
        }
        return new File(file.getParentFile(), name + "." + EXTENSION).toPath();
    }
}
