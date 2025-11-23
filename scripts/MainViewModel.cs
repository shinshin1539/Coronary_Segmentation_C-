using iTSurgery.CardioFlowDesignFramework.Common.Coordinate;
using iTSurgery.CardioFlowDesignFramework.Matrix;
using iTSurgery.CardioFlowDesignFramework.Unity;
using iTSurgery.CardioFlowDesignFramework.Unity.Graphics;
using iTSurgery.Common;
using iTSurgery.iTSurgFramework;
using iTSurgery.iTSurgModels;
using iTSurgery.Shader;
using iTSurgery.UI;
using SFB;
using System;
using System.Collections;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.Events;
using UnityEngine.UI;


namespace iTSurgery.iTSurgManagers.Processors
{
    public class MainViewModel
    {
        ////////// Singleton impelmentation ////////////////
        private static MainViewModel _instance;
        public static MainViewModel Instance
        {
            get
            {
                if (_instance == null)
                {
                    _instance = new MainViewModel();
                }
                return _instance;
            }
        }
        private MainViewModel()
        {
            UIProcessor = new UIProcessor(this);
            MaskProcessor = new MaskProcessor(this);
            ExportProcessor = new ExportProcessor(this);
            UtilityProcessor = new UtilityProcessor(this);
            TimeProcessor = new TimeProcessor(this);
        }

        ////////// Accessor to singleton classes ////////////
        private MainView mainView => MainView.Instance;
        private iTSPreModel model => iTSPreModel.Instance;

        ////////// Accessor to iTSurgery Essentials ////////////
        public ViewTarget2DGPU ViewTarget2D => mainView.ViewTarget2D;
        public ViewTarget3D ViewTarget3D => mainView.ViewTarget3D;
        public CameraControl CameraControl2D => mainView.CameraControl2D;
        public CameraControl CameraControl3D => mainView.CameraControl3D;
        public RawImgMouseControl MouseControl2D => mainView.MouseControl2D;
        public RawImgMouseControl MouseControl3D => mainView.MouseControl3D;

        ////////////////  Unique Parameters //////////////////////
        public UnityEvent<float> OnSliderSliceValueChanged = new UnityEvent<float>();
        public float CurrentTime
        {
            get => iTSPreModel.Instance.CurrentTime;
            set
            {
                iTSPreModel.Instance.CurrentTime = value;
                if (mainView.CurrentPhaseText != null)
                    mainView.CurrentPhaseText.text = CurrentPhaseDisplay;
            }
        }
        public string CurrentPhaseDisplay
        {
            get
            {
                int currentPhase = 0;
                if (DisplayTimeCoord != null)
                    currentPhase = DisplayTimeCoord.GetPhaseIndexInt(CurrentTime);
                var currentTime = this.CurrentTime;

                //var str = currentPhase.ToString() + $"({currentTime} s)";
                var str = $"{currentTime} s";
                return str;
            }
        }
        private TimeCoordinate _timeCoord;
        public TimeCoordinate DisplayTimeCoord
        {
            get
            {
                if (_timeCoord == null)
                {
                    if (model.SelectedVelLayer != null)
                        _timeCoord = model.SelectedVelLayer.TimeCoord;
                }
                return _timeCoord;
            }
            set
            {
                _timeCoord = value.Clone();
            }
        }
        public bool ProjectOpened { get; internal set; }
        public bool IsPlayingAnimation { get; set; }

        public bool ZAxisRotation
        {
            get
            {
                return CameraControl3D.RollAroundZAxis;
            }
            set
            {
                CameraControl3D.RollAroundZAxis = value;
            }

        }

        ///////////////// Parameter Bindings to view ////////////////////////



        ///////////////// Processors ////////////////////////
        public CoroutineRunner CoroutineRunner => CoroutineRunner.Instance;
        private IProcessor currentProcessor;
        public IProcessor CurrentProcessor
        {
            get { return currentProcessor; }
            set
            {
                currentProcessor = value;
                OnPropertyChanged(nameof(CurrentProcessor));
            }
        }

        private bool _canOperateButtons = false;
        public bool CanOperateButtons
        {
            get => _canOperateButtons;
            set
            {
                if (_canOperateButtons != value)
                {
                    _canOperateButtons = value;
                    PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(CanOperateButtons)));
                }
            }
        }

        private bool _isFlowUIVisible = false;
        public bool IsFlowUIVisible
        {
            get => _isFlowUIVisible;
            set
            {
                if (_isFlowUIVisible != value)
                {
                    _isFlowUIVisible = value;
                    PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(IsFlowUIVisible)));
                }
            }
        }

        private bool _canRegister;
        public bool CanRegister
        {
            get => _canRegister;
            set
            {
                if (_canRegister != value)
                {
                    _canRegister = value;
                    PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(CanRegister)));
                }
            }
        }

        // Update the CanRegister flag based on how many geometry layers exist.
        public void UpdateCanRegister()
        {
            CanRegister = iTSPreModel.Instance.GeoLayers.Count > 1;
        }

        private IProcessor regularProcess;
        public IProcessor RegularProcess
        {
            get { return regularProcess; }
            set
            {
                regularProcess = value;
                OnPropertyChanged(nameof(RegularProcess));
            }
        }
        public string CurrentProjectFilePath { get; set; }
        public string CurrentProjectFileName { get => Path.GetFileName(CurrentProjectFilePath); }
        public string CurrentProjectFolderPath { get => Directory.GetParent(CurrentProjectFilePath).ToString(); }

        public UIProcessor UIProcessor { get; }
        public MaskProcessor MaskProcessor { get; }
        public ExportProcessor ExportProcessor { get; }
        public RegularProcessor RegularProcessor { get; }
        public UtilityProcessor UtilityProcessor { get; }
        public TimeProcessor TimeProcessor { get; }
        public bool IsInHeavyProcess { get; internal set; }

        public bool IsThresholdExtend
        {
            get => ThresholdProcessor.Instance.IsThresholdExtend;
            set
            {
                ThresholdProcessor.Instance.IsThresholdExtend = value;
            }
        }
        public void UpdateConduitSize(string rad)
        {
            if (float.TryParse(rad, out var radius))
            {
                ConduitProcessor.Instance.UpdateCondSize(rad);
            }
        }

        public void StartProcessorOrToggle(IProcessor newProcess)
        {
            if (CurrentProcessor == newProcess)
            {
                if (newProcess != NullProcessorTest.Instance)
                {
                    // need to check otherwise will cause an infinite loop
                    StartNullTest();
                }
            }

            if (CurrentProcessor != null)
            {
                CurrentProcessor.EndProcess();
                CurrentProcessor.IsEnabled = false;
            }
            if (newProcess != null)
            {
                CurrentProcessor = newProcess;
                CurrentProcessor.StartProcess();
                CurrentProcessor.IsEnabled = true;
            }
        }

        public void ResetAllButtonColors()
        {
            iTSurgery.UI.ButtonColorManager.ResetAllButtonColors();
        }

        //////////// Button Bindings /////////////////////////////
        public void StartThreshold() => StartProcessorOrToggle(ThresholdProcessor.Instance);
        public void StartSweep() => StartProcessorOrToggle(SweepProcessor.Instance);
        public void StartMaskDraw() => StartProcessorOrToggle(MaskEditProcessor.Instance);
        public void StartOrientation() => StartProcessorOrToggle(OrientationProcessor.Instance);
        public void StartMaskErase3D() => StartProcessorOrToggle(MaskErase3DProcessor.Instance);
        public void StartSculpt() => StartProcessorOrToggle(SculptProcessor.Instance);
        public void StartConduit() => StartProcessorOrToggle(ConduitProcessor.Instance);
        public void StartRGErase() => StartProcessorOrToggle(RGEraseProcessor.Instance);
        public void StartMeasureLength() => StartProcessorOrToggle(MeasureLengthProcessor.Instance);
        public void StartMeasureWallMetricsAndTogglePressure()
        {
            StartProcessorOrToggle(MeasureWallMetricsProcessor.Instance);
            MeasureWallMetricsProcessor.Instance.TogglePressure();
        }

        public void StartMeasureWallMetricsAndToggleWSS()
        {
            StartProcessorOrToggle(MeasureWallMetricsProcessor.Instance);
            MeasureWallMetricsProcessor.Instance.ToggleWSS();
        }

        public void StartMeasureWallMetricsAndToggleTAWSS()
        {
            StartProcessorOrToggle(MeasureWallMetricsProcessor.Instance);
            MeasureWallMetricsProcessor.Instance.ToggleTAWSS();
        }

        public void StartShapeMatchingTest() => StartProcessorOrToggle(iTSurgery.iTSurgManagers.Processors.TestFunctionProcessor.Instance);
        public void StartPlaneDefinition() => StartProcessorOrToggle(StreamlinePlaneProcessor.Instance);
        public void StartFlowRate() => StartProcessorOrToggle(FlowRateMeasureProcessor.Instance);
        public void StartPathline() => StartProcessorOrToggle(PathlineProcessor.Instance);
        public void StartNullTest() => StartProcessorOrToggle(NullProcessorTest.Instance);
        public void StartSmartRG()
        {
            StartProcessorOrToggle(SmartRGProcessor.Instance);
            SmartRGProcessor.Instance.SelectDrawMode();
            SmartRGProcessor.Instance.RayWidth = 3;
            SmartRGProcessor.Instance.NumSmoothing = 1;
            SmartRGProcessor.Instance.ThresholdRate = 0.75f;
        }
        public void StartSmartRGThin()
        {
            StartProcessorOrToggle(SmartRGProcessor.Instance);
            SmartRGProcessor.Instance.SelectDrawMode();
            SmartRGProcessor.Instance.RayWidth = 1;
            SmartRGProcessor.Instance.NumSmoothing = 0;
            SmartRGProcessor.Instance.ThresholdRate = 0.5f;
        }
        public void StartSmartBrush()
        {
            StartProcessorOrToggle(SmartBrushProcessor.Instance);
            SmartBrushProcessor.Instance.SelectDrawMode();
            SmartBrushProcessor.Instance.RayWidth = 1;
            SmartBrushProcessor.Instance.ThresholdRate = 0.3f;
        }

        public void StartSculpt_DrawErase()
        {
            StartProcessorOrToggle(SculptProcessor.Instance);
            SculptProcessor.Instance.DrawEraseButtonClicked();
        }
        public void StartSculpt_FillScrape()
        {
            StartProcessorOrToggle(SculptProcessor.Instance);
            SculptProcessor.Instance.FillScrapeButtonClicked();
        }
        public void StartSculpt_Smooth()
        {
            StartProcessorOrToggle(SculptProcessor.Instance);
            SculptProcessor.Instance.SmoothButtonClicked();
        }
        public void StartSculpt_Grab()
        {
            StartProcessorOrToggle(SculptProcessor.Instance);
            SculptProcessor.Instance.GrabButtonClicked();
        }

        public void StartMPR3D() => StartProcessorOrToggle(MPR3DProcessor.Instance);


        public void TestImportSTL() => ProjectProcessor.ImportSTL();
        public void TestExportMask() => ExportProcessor.TestExportMask();

        public void ImportDicom()
        {
            DicomIOProcessor.ImportDicomFolders();
            InitializeView();
        }
        //ThresholdProcessor
        public void OnThresholdOkButtonClicked() => ThresholdProcessor.Instance.OKButtonClicked();
        public void OnThresholdCancelButtonClicked() => ThresholdProcessor.Instance.CancelButtonClicked();

        public void AddNewMask() => MaskProcessor.AddNewMask();

        public void AddCopiedMask() => MaskProcessor.CopyMaskLayer();

        public void ForwardPhase() => TimeProcessor.ForwardPhase();
        public void BackwardPhase() => TimeProcessor.BackwardPhase();

        public void ForwardPhaseAsync() => TimeProcessor.ForwardPhaseAsync();
        public void BackwardPhaseAsync() => TimeProcessor.BackwardPhaseAsync();
        public void SwitchShading() => UIProcessor.SwitchShading();
        public void ImportFlowData() => ProjectProcessor.ImportFlowData();
        public void DebugReloadVR() => UtilityProcessor.DebugReloadVR();
        public void CalculateEnergyLoss() => UtilityProcessor.CalculateEnergyLoss();
        public void ExportScreenShot3D() => ExportProcessor.ExportScreenShot3D();

        public void ExportNifti() => ExportProcessor.ExportNifti();
        public void Undo() => UtilityProcessor.Undo();
        public void Redo() => UtilityProcessor.Redo();
        public void PlayStopAnimation() => TimeProcessor.PlayStopAnimation();
        public void TestImportMask() => MaskProcessor.ImportMask();
        public void DebugMaskReconvert() => MaskProcessor.DebugMaskReconvert();
        public void ExportMovie3D() => ExportProcessor.ExportMovie3D();

        public void SaveProject() => ProjectProcessor.SaveProjectAs();

        public void DebugSmoothMask() => MaskProcessor.DebugSmoothMask();
        public void DebugDilate() => MaskProcessor.DebugDilate();
        public void DebugErosion() => MaskProcessor.DebugErosion();
        public void CleanUp() => MaskProcessor.CleanUp();
        public void SaveProjectSameName() => ProjectProcessor.SaveProjectOverWrite();
        public void InitializeView() => UIProcessor.InitializeView();
        //CondutiProcessor
        public void OnCouduitBake() => ConduitProcessor.Instance.Bake();
        public void OnConduitClearLine() => ConduitProcessor.Instance.ClearLine();
        public void OnConduitEndProcess() => ConduitProcessor.Instance.EndProcess();
        //SculptProcessor
        public void OnSculptDrawErase() => SculptProcessor.Instance.DrawEraseButtonClicked();
        public void OnSculptFillScrape() => SculptProcessor.Instance.FillScrapeButtonClicked();
        public void OnSculptSmooth() => SculptProcessor.Instance.SmoothButtonClicked();
        public void OnSculptFit() => SculptProcessor.Instance.FitBrushButtonClicked();
        public void OnSculptGrab() => SculptProcessor.Instance.GrabButtonClicked();
        public void OnSculptEndProcess() => SculptProcessor.Instance.EndProcess();
        public void UpdateBrushStrength(float value) => SculptProcessor.Instance.BrushStlength = value;
        //SmartRGProcessor
        public void OnSmartRGSelectDrawMode() => SmartRGProcessor.Instance.SelectDrawMode();
        public void OnSmartRGSelectEraseMode() => SmartRGProcessor.Instance.SelectEraseMode();
        public void OnSmartRGApplyRemove() => SmartRGProcessor.Instance.ApplyRemove();
        public void OnSmartRGApplyReverse() => SmartRGProcessor.Instance.ApplyReverse();
        public void OnSmartRGCancel() => SmartRGProcessor.Instance.Cancel();

        //RGEraseProcessor
        public void OnRGEraseApply() => RGEraseProcessor.Instance.EraseApplyButtonClicked();
        public void OnRGEraseReverse() => RGEraseProcessor.Instance.ReverseApplyButtonClicked();
        public void OnRGEraseCancel() => RGEraseProcessor.Instance.CancelButtonClicked();
        //PathlineProcessor
        public void OnPathlineSetRed() => PathlineProcessor.Instance.SetRed();
        public void OnPathlineSetBlue() => PathlineProcessor.Instance.SetBlue();
        public void OnPathlineSetGreen() => PathlineProcessor.Instance.SetGreen();
        public void OnPathlineSetYellow() => PathlineProcessor.Instance.SetYellow();
        public void OnPathlineClear() => PathlineProcessor.Instance.Clear();
        public void OnPathlineResetPathline() => PathlineProcessor.Instance.ResetPathline();
        //StreamlinePlaneProcessor
        public void OnStreamlinePlaneSetRed() => StreamlinePlaneProcessor.Instance.SetRed();
        public void OnStreamlinePlaneSetBlue() => StreamlinePlaneProcessor.Instance.SetBlue();
        public void OnStreamlinePlaneSetGreen() => StreamlinePlaneProcessor.Instance.SetGreen();
        public void OnStreamlinePlaneSetYellow() => StreamlinePlaneProcessor.Instance.SetYellow();
        public void OnStreamlinePlaneClear() => StreamlinePlaneProcessor.Instance.Clear();

        //SmartBrushProcessor
        public void OnSmartBrushSelectDrawMode() => SmartBrushProcessor.Instance.SelectDrawMode();
        public void OnSmartBrushSelectEraseMode() => SmartBrushProcessor.Instance.SelectEraseMode();
        public void OnSmartBrushApplyDraw() => SmartBrushProcessor.Instance.ApplyDraw();
        public void OnSmartBrushApplyReverse() => SmartBrushProcessor.Instance.ApplyReverse();
        public void OnSmartBrushCancel() => SmartBrushProcessor.Instance.Cancel();

        public void OnContinuousRedraw() => UtilityProcessor.DebugContinuousRedraw();

        //MaskEditProcessor
        public void OnMaskEditDrawMode() => MaskEditProcessor.Instance.SetDrawMode();
        public void OnMaskEditEraseMode() => MaskEditProcessor.Instance.SetEraseMode();
        public void OnMaskEditEnd() => MaskEditProcessor.Instance.EndMaskEdit();
        public void OnMaskEditBrushSizeChanged(float size) => MaskEditProcessor.Instance.SetBrushRadius(size);

        //SweepProcessor
        public void OnSweepDrawClicked() => SweepProcessor.Instance.Draw();
        public void OnSweepEraseClicked() => SweepProcessor.Instance.Erase();
        public void OnSweepEnd() => SweepProcessor.Instance.EndProcess();
        public void OnSweepCleanClicked() => SweepProcessor.Instance.Clear();
        public void OnSweepBrushSizeChanged(float size) => SweepProcessor.Instance.SetBrushRadius(size);

        public void OpenProject()
        {
            ProjectProcessor.OpenProject();
            ShowUIBlocker();

            //InitializeView();
        }
        public void ResetGeoClut()
        {
            var clut = ClutLibrary.Instance.ClutGeo2D;
            if (clut == null)
                return;

            if (model.SelectedGeoLayer == null || model.SelectedGeoLayer.Geo == null)
                return;
            var geo = model.SelectedGeoLayer.Geo;

            if (geo.DefaultMax != null && geo.DefaultMin != null)
            {
                //var min = (short)geo.DefaultMin;
                //var max = (short)geo.DefaultMax;
                //var w = (max - min) * 0.3f;
                //clut.SetWWWL(100, max);
                //clut.Min = max-10;
                clut.SetWWWL(1000, 0);

            }

            SyncWWWLValuesToSlider();
        }

        public void ImportNifti()
        {
            ProjectProcessor.ImportNifti();
        }
        public async void StartCoronarySegmentationWithPython()
        {
            try
            {
                UpdateProgress(0, "nnUNet: preparing...");

                // Locate the user-provided Python executable and nnUNet model directory.
                string pythonExe = @"D:\Users\cfd-d\Desktop\kasama\3DUNet\.3DUnet\Scripts\nnUNetv2_predict.exe";
                string modelsDir = @"D:\Users\cfd-d\Desktop\kasama\iTSurgeryUnity\models\nnUNet_results";


                // Convert the paths to absolute form for safety.
                pythonExe = Path.GetFullPath(pythonExe);
                modelsDir = Path.GetFullPath(modelsDir);

                var opt = new NnUNetRunner.Options
                {
                    DatasetIdOrName = "Dataset010_coronary",
                    Config = "3d_fullres",
                    Folds = "0",
                    Trainer = "nnUNetTrainer_100epochs",
                    Plans = "nnUNetResEncUNetMPlans",
                    DisableTTA = true
                };

                string caseId = $"case_{DateTime.Now:yyyyMMdd_HHmmss}";
                UpdateProgress(10, "nnUNet: writing CT inputs and starting inference...");

                int layerIndex = await MaskProcessor.RunNnUNetOneClickAsync(caseId, pythonExe, modelsDir, opt);

                UpdateProgress(100, $"nnUNet: finished (layer {layerIndex})");
            }
            catch (Exception ex)
            {
                // Avoid spamming the UI when exceptions are thrown.
                UpdateProgress(0, "nnUNet: error\n" + ex.ToString());
                Debug.Log(ex.Message);
            }
        }
        public enum CoronaryPredictorFlavor
        {
            Float16,
            Float32
        }

        //change here Float32 or 16
        public CoronaryPredictorFlavor CoronaryPredictorSelection { get; set; } = CoronaryPredictorFlavor.Float16;

        private string _coronaryOnnxOverridePath;
        public string CoronaryOnnxOverridePath
        {
            get => _coronaryOnnxOverridePath;
            set => _coronaryOnnxOverridePath = string.IsNullOrWhiteSpace(value) ? null : value;
        }

        private OnnxPredictorDML _predictorFp16;
        private string _predictorFp16Path;

        private OnnxPredictorDML32 _predictorFp32;
        private string _predictorFp32Path;
        public void StartCoronarySegmentation()
        {
            try
            {
                var model = iTSPreModel.Instance;
                var geo = model.Geo;
                if (geo == null) { Debug.LogError("No CT geometry loaded."); return; }

                Debug.Log("start predoct");
                var mask = RunCoronaryPredictor(geo);
                if (mask == null)
                {
                    Debug.LogError("Failed to run coronary segmentation because the predictor could not be initialized.");
                    return;
                }

                // Apply the result to the UI.
                var (id, layer) = model.AddMask("coronary", mask);
                UpdateLayersUI();
                UIProcessor.InitializeView();

                Debug.Log("inference done.");
            }
            catch (Exception ex)
            {

                Debug.LogError(ex);
            }
        }
        private string ResolveCoronaryOnnxPath()
        {
            if (!string.IsNullOrWhiteSpace(_coronaryOnnxOverridePath))
            {
                try
                {
                    return Path.GetFullPath(_coronaryOnnxOverridePath);
                }
                catch (Exception ex)
                {
                    Debug.LogError($"Invalid ONNX override path '{_coronaryOnnxOverridePath}': {ex.Message}");
                    return null;
                }
            }

            string fileName = CoronaryPredictorSelection == CoronaryPredictorFlavor.Float32
                ? "coronary32.onnx"
                : "coronary16.onnx";
            return Path.Combine(Application.streamingAssetsPath, fileName);
        }

        private Mask4DB RunCoronaryPredictor(Geometry geo)
        {
            string onnxPath = ResolveCoronaryOnnxPath();
            if (string.IsNullOrEmpty(onnxPath) || !File.Exists(onnxPath))
            {
                Debug.LogError($"ONNX not found. Checked path: {(string.IsNullOrEmpty(onnxPath) ? "<null>" : onnxPath)}");
                return null;
            }

            switch (CoronaryPredictorSelection)
            {
                case CoronaryPredictorFlavor.Float32:
                    if (_predictorFp32 == null || !string.Equals(_predictorFp32Path, onnxPath, StringComparison.OrdinalIgnoreCase))
                    {
                        _predictorFp32?.Dispose();
                        _predictorFp32 = new OnnxPredictorDML32(onnxPath);
                        _predictorFp32Path = onnxPath;
                    }
                    return _predictorFp32.Run(geo);

                default:
                    if (_predictorFp16 == null || !string.Equals(_predictorFp16Path, onnxPath, StringComparison.OrdinalIgnoreCase))
                    {
                        _predictorFp16?.Dispose();
                        _predictorFp16 = new OnnxPredictorDML(onnxPath);
                        _predictorFp16Path = onnxPath;
                    }
                    return _predictorFp16.Run(geo);
            }
        }
        //FlowVisualizeSettingManager : Handles visualization settings, both for wall transperancy and color ranges for metrics like Streamline, Pressure, WSS, etc.

        public void UpdateWallTransparency(float value) => FlowVisualizeSettingManager.UpdateWallTransparency(value);
        public void UpdateStreamlineMin(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutStreamline, ClutLibrary.ClutBoundType.Min);
        public void UpdateStreamlineMax(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutStreamline, ClutLibrary.ClutBoundType.Max);
        public void UpdatePressureMin(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutPressure, ClutLibrary.ClutBoundType.Min);
        public void UpdatePressureMax(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutPressure, ClutLibrary.ClutBoundType.Max);
        public void UpdateWSSMin(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutWSS, ClutLibrary.ClutBoundType.Min);
        public void UpdateWSSMax(string strValue) => FlowVisualizeSettingManager.UpdateMetricColorRange(strValue, ClutLibrary.Instance.ClutWSS, ClutLibrary.ClutBoundType.Max);

        //Initializes all Color Bar ranges for each metric based on extrema values from the model
        public void InitializeColorBarRanges(Dictionary<string, (float min, float max)> extrema)
        {
            UpdateStreamlineMax(extrema["Velocity"].max.ToString());
            UpdateStreamlineMin(extrema["Velocity"].min.ToString());
            UpdatePressureMax(UnitConversions.PaOverBloodDensityToMmHg(extrema["Pressure"].max).ToString());
            UpdatePressureMin(UnitConversions.PaOverBloodDensityToMmHg(extrema["Pressure"].min).ToString());
            UpdateWSSMax(UnitConversions.PaOverBloodDensityToPa(extrema["WSS"].max).ToString());
            UpdateWSSMin(UnitConversions.PaOverBloodDensityToPa(extrema["WSS"].min).ToString());
            //Can add more methods here for other metrics as needed
        }

        //Update all UI text range fields (called to update them to the max/min values of each respective metric whenever a new flow file is loaded)
        public void UpdateMetricRangeTextFields(Dictionary<string, (float, float)> extrema) => MainView.Instance.UpdateMetricRangeTextFields(extrema);

        //Layers Control
        public void UpdateLayersUI()
        {
            // GeneralLayersBox
            var generalLayerBoxUI = mainView.LayersBox;
            if (generalLayerBoxUI == null)
                return;

            // Clear existing UI entries.
            generalLayerBoxUI.ClearChildren();

            // Keep track of mask layer ids that were already added.
            var existingMaskLayerKeys = new HashSet<int>();

            // Add geometry layers.
            foreach (var pair in model.GeoLayers)
            {
                AddLayerUI(pair.Value, pair.Key);

                // Add mask layers linked to each geometry layer.
                foreach (var m in pair.Value.ChildrenMask)
                {
                    if (!existingMaskLayerKeys.Contains(m.Key)) // Skip duplicates.
                    {
                        AddLayerUI(m.Value, m.Key);
                        existingMaskLayerKeys.Add(m.Key); // Remember that this key is already tracked.
                    }
                }
            }

            // Add velocity layers.
            foreach (var pair in model.VelLayers)
            {
                AddLayerUI(pair.Value, pair.Key);

                // Add mask layers linked to each velocity layer.
                foreach (var m in pair.Value.ChildrenMask)
                {
                    if (!existingMaskLayerKeys.Contains(m.Key)) // Skip duplicates.
                    {
                        AddLayerUI(m.Value, m.Key);
                        existingMaskLayerKeys.Add(m.Key); // Remember that this key is already tracked.
                    }
                }
            }

            // Add any remaining standalone mask layers.
            foreach (var maskPair in model.MaskLayers)
            {
                if (!existingMaskLayerKeys.Contains(maskPair.Key)) // Skip duplicates.
                {
                    AddLayerUI(maskPair.Value, maskPair.Key);
                    existingMaskLayerKeys.Add(maskPair.Key); // Remember that this key is already tracked.
                }
            }

            // Ensure the newest mask becomes selected.
            if (model.MaskLayers.Count > 0 && !model.MaskLayers.ContainsKey(model.SelectedMaskIndex))
            {
                SelectMask(model.MaskLayers.Keys.Last()); // Select the most recently added mask.
            }

            // Refresh selection state.
            UpdateSelection();

            // Rebuild the UI layout.
            ForceRefreshUILayout();

            //



        }


        public void ForceRefreshUILayout()
        {
            var canvas = GameObject.Find("CanvasMain");
            LayoutRebuilder.ForceRebuildLayoutImmediate(canvas.transform as RectTransform);
        }
        public void SelectGeo(int correspondingGeoIndex)
        {
            model.SelectedGeoIndex = correspondingGeoIndex;

            // Keep the slice position consistent.
            var currentCoord = ViewTarget2D.DisplayCoordinate;
            var currentGlobalPosCenter = currentCoord.GetGlobalCoordinate(currentCoord.Columns * 0.5f, currentCoord.Rows * 0.5f, ViewTarget2D.CurrentSlice);
            var newCoord = model.Geo;
            var newVoxCoordCenter = newCoord.GetVoxelCoordinateFloat(currentGlobalPosCenter);

            ViewTarget2D.SetCoordinate(newCoord, (int)newVoxCoordCenter[2], CameraControl2D);

            UpdateSelection();

            ViewTarget2D.Redraw();
            ViewTarget3D.Redraw();
        }
        public void RemoveGeo(int correspondingGeoIndex)
        {
            if (model.GeoLayers.Count <= 1)
                return;
            if (model.GeoLayers.ContainsKey(correspondingGeoIndex))
            {
                model.GeoLayers[correspondingGeoIndex].Dispose();
                model.GeoLayers.Remove(correspondingGeoIndex);
            }
            UpdateCanRegister();
            UpdateLayersUI();
        }
        private void AddLayerUI(LayerBase layer, int index)
        {
            var preFab = mainView.TreeLayerUnitPrefab;
            var generalLayerBoxUI = mainView.LayersBox;

            var LayerUI = GameObject.Instantiate(preFab, generalLayerBoxUI.transform);
            var uiController = LayerUI.GetComponent<TreeLayerUIController>();
            // Hide the TMP_InputField by default.
            TMP_InputField inputField = uiController.GetComponentInChildren<TMP_InputField>();
            if (inputField != null)
            {
                // Use a CanvasGroup so it starts hidden.
                CanvasGroup canvasGroup = inputField.GetComponent<CanvasGroup>();
                if (canvasGroup == null)
                {
                    canvasGroup = inputField.gameObject.AddComponent<CanvasGroup>();
                }
                canvasGroup.alpha = 0;        // Hidden
                canvasGroup.interactable = false;  // Input disabled
                canvasGroup.blocksRaycasts = false;  // Ignore raycasts
            }

            // Geometry layer wiring.
            if (layer is GeometryLayer)
            {
                uiController.InitData(layer.Name, false, index, TreeLayerUIController.LayerType.Geo);
                uiController.SelectedColor = new Color(0f, 0.2f, 0.3f);

                uiController.OnDeleteButtonClicked = (e) =>
                {
                    RemoveGeo(e.LayerIndex);
                };

                uiController.OnTitleBarClicked = (e) =>
                {
                    SelectGeo(e.LayerIndex);
                };
            }
            // Velocity layer wiring.
            else if (layer is VelocityLayer)
            {
                uiController.InitData(layer.Name, false, index, TreeLayerUIController.LayerType.VelItFlow);
                uiController.SelectedColor = new Color(0.3f, 0f, 0f);

                uiController.OnDeleteButtonClicked = (e) =>
                {
                    RemoveVel(e.LayerIndex);
                };

                uiController.OnTitleBarClicked = (e) =>
                {
                    SelectVel(e.LayerIndex);
                };
            }
            // Mask layer wiring.
            else if (layer is MaskLayer)
            {
                uiController.InitData(layer.Name, false, index, TreeLayerUIController.LayerType.Mask);
                uiController.SelectedColor = ((MaskLayer)layer).Color.ToUnityColor();

                uiController.Indent = 1;

                uiController.OnDeleteButtonClicked = (e) =>
                {
                    RemoveMask(e.LayerIndex);
                };

                uiController.OnTitleBarClicked = (e) =>
                {
                    SelectMask(e.LayerIndex);
                };
                // When the rename button is clicked.
                uiController.OnRenameButtonClicked = (e) =>
                {
                    RenameMask(e.LayerIndex, e);  // Call the rename helper.
                };
            }
        }

        // Handle rename requests.
        private void RenameMask(int layerIndex, TreeLayerUIController uiController)
        {
            // Cache the current name.
            string currentName = uiController.TitleName;

            // Show an input field so the user can type a new name.
            ShowRenameInputField(uiController, layerIndex);
        }
        // Show the input field and handle the rename workflow.
        private void ShowRenameInputField(TreeLayerUIController uiController, int layerIndex)
        {
            TMP_InputField inputField = uiController.GetComponentInChildren<TMP_InputField>();

            if (inputField != null)
            {
                // Use a CanvasGroup to control visibility.
                CanvasGroup canvasGroup = inputField.GetComponent<CanvasGroup>();
                if (canvasGroup == null)
                {
                    canvasGroup = inputField.gameObject.AddComponent<CanvasGroup>();
                }

                // Show the input field.
                canvasGroup.alpha = 1;        // Visible
                canvasGroup.interactable = true;  // Allow interaction
                canvasGroup.blocksRaycasts = true;  // Allow raycasts
                inputField.text = uiController.TitleName;  // Display the current name
                inputField.Select();  // Focus the input field

                // Configure the completion handler.
                inputField.onEndEdit.RemoveAllListeners();  // Clear previous listeners
                inputField.onEndEdit.AddListener((newName) =>
                {
                    if (!string.IsNullOrEmpty(newName))
                    {
                        // Update the name.
                        uiController.TitleName = newName;

                        // Sync the backing mask metadata.
                        var mask = model.MaskLayers[layerIndex];
                        mask.Name = newName;

                        // Refresh the UI.
                        UpdateLayersUI();
                    }

                    // Hide the input field again.
                    canvasGroup.alpha = 0;        // Hidden
                    canvasGroup.interactable = false;  // Input disabled
                    canvasGroup.blocksRaycasts = false;  // Ignore raycasts
                });
            }
            else
            {
                Debug.LogError("TMP_InputField was not found.");
            }
        }

        public void RemoveMask(int maskIndex)
        {
            if (model.MaskLayers.Count <= 1)
                return;
            if (model.MaskLayers.ContainsKey(maskIndex))
            {
                model.MaskLayers[maskIndex].Dispose();
                model.MaskLayers.Remove(maskIndex);
            }


            foreach (var l in model.GeoLayers)
            {
                var newMasks = new Dictionary<int, MaskLayer>();
                foreach (var m in l.Value.ChildrenMask)
                    if (!m.Value.IsDisposed)
                        newMasks.Add(m.Key, m.Value);
                l.Value.ChildrenMask = newMasks;
            }
            foreach (var l in model.VelLayers)
            {
                var newMasks = new Dictionary<int, MaskLayer>();
                foreach (var m in l.Value.ChildrenMask)
                    if (!m.Value.IsDisposed)
                        newMasks.Add(m.Key, m.Value);
                l.Value.ChildrenMask = newMasks;
            }
            UpdateLayersUI();
        }
        public void SelectMask(int maskIndex)
        {
            StartProcessorOrToggle(NullProcessorTest.Instance);
            ResetAllButtonColors();

            model.SelectedMaskIndex = maskIndex;
            // Toggle visibility so that only the selected mask stays visible.
            foreach (var kv in model.MaskLayers)
            {
                kv.Value.Visible = (kv.Key == maskIndex);
            }
            UpdateSelection();
            ViewTarget2D.Redraw();
            ViewTarget3D.Redraw();
        }
        public void SelectVel(int layerIndex)
        {
            model.SelectedVelIndex = layerIndex;
            MainViewModel.Instance.DisplayTimeCoord = model.SelectedVelLayer.TimeCoord;

            UpdateSelection();
            ViewTarget2D.Redraw();
            ViewTarget3D.Redraw();
        }
        public void RemoveVel(int index)
        {
            if (model.VelLayers.Count <= 1)
                return;
            if (model.VelLayers.ContainsKey(index))
            {
                model.VelLayers[index].Dispose();
                model.VelLayers.Remove(index);
            }
            UpdateLayersUI();
        }
        public void UpdateSelection()
        {
            var generalLayerBoxUI = mainView.LayersBox;
            if (generalLayerBoxUI == null)
                return;

            // Update the UI state for each existing layer.
            foreach (var layer in generalLayerBoxUI.GetChildren())
            {
                var uiControl = layer.GetComponent<TreeLayerUIController>();

                // Geometry layer selection handling.
                if (uiControl.TypeOfLayer == TreeLayerUIController.LayerType.Geo)
                {
                    uiControl.IsSelected = uiControl.LayerIndex == model.SelectedGeoIndex;
                }
                // Mask layer selection handling.
                else if (uiControl.TypeOfLayer == TreeLayerUIController.LayerType.Mask)
                {
                    uiControl.IsSelected = uiControl.LayerIndex == model.SelectedMaskIndex;
                }
                // Velocity layer selection handling.
                else if (uiControl.TypeOfLayer == TreeLayerUIController.LayerType.VelItFlow)
                {
                    uiControl.IsSelected = uiControl.LayerIndex == model.SelectedVelIndex;
                }
            }

            // Focus the selected layer in the 3D camera when possible.
            LookSelectedLayer3DCamera();
        }

        public void LookSelectedLayer3DCamera()
        {
            if (model.Geo == null || CameraControl3D == null)
                return;
            var center = model.Geo.Center.ToVector3();
            CameraControl3D.SetCameraFocus(center, 0.2f);
        }


        //Viw2D
        public void SyncWWWLValuesToSlider()
        {
            var clut = ClutLibrary.Instance.ClutGeo2D;
            (var currentWW, var currentWL) = clut.GetWWWL();
            mainView.SliderWW.value = currentWW;
            mainView.SliderWL.value = currentWL;
        }
        public void SetThresholdExtend(bool isOn)
        {
            if (ThresholdProcessor.Instance != null)
            {
                ThresholdProcessor.Instance.IsThresholdExtend = isOn;
            }
            else
            {
                Debug.LogError("ThresholdProcessor.Instance is null. Ensure it is initialized before using.");
            }
        }
        //UI Init
        public void InitializeUIs()
        {
            //Sync CurrentSlice => Slider.
            this.ViewTarget2D.OnSliceChanged += (f) =>
            {
                mainView.SliderSlice.value = f;
                if (mainView.SliderSlice.maxValue != ViewTarget2D.DisplayCoordinate.Slices - 1)
                    mainView.SliderSlice.maxValue = ViewTarget2D.DisplayCoordinate.Slices - 1;
            };

            //Initialize Slice Slider Sync Slider=> Currentslice.
            mainView.SliderSlice.onValueChanged.RemoveAllListeners();
            mainView.SliderSlice.onValueChanged.AddListener((f) =>
            {
                OnSliderSliceValueChanged.Invoke(f);
                this.ViewTarget2D.CurrentSlice = (int)f;
            });

            mainView.SliderLighting3D.onValueChanged.RemoveAllListeners();
            mainView.SliderLighting3D.onValueChanged.AddListener((f) =>
            {
                MaterialLibrary.Instance.VRMaterial3.SetFloat("_Max", f);
                CameraControl3D.Redraw();
            });


            // Registering events in both directions is safe because the slider prevents recursion.


            //Initialize WWWL Sliders;
            var clut = ClutLibrary.Instance.ClutGeo2D;
            var action = new UnityAction<float>((_) =>
            {
                var ww = mainView.SliderWW.value;
                var wl = mainView.SliderWL.value;
                clut.SetWWWL(ww, wl);
                ViewTarget2D.Redraw();
            });
            var initialWWWL = clut.GetWWWL();
            mainView.SliderWW.value = initialWWWL.Item1;
            mainView.SliderWL.value = initialWWWL.Item2;

            mainView.SliderWW.onValueChanged.RemoveAllListeners();
            mainView.SliderWW.onValueChanged.AddListener(action);
            mainView.SliderWL.onValueChanged.RemoveAllListeners();
            mainView.SliderWL.onValueChanged.AddListener(action);
        }


        // Events
        public event PropertyChangedEventHandler PropertyChanged;
        protected virtual void OnPropertyChanged(string propertyName)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
        public void UpdateProgress(float percentage, string text)
        {
            if (mainView.ProgressBar == null)
                return;

            mainView.ProgressBar.StartProgressBar();
            mainView.ProgressBar.UpdateValue(percentage, text);
            if (percentage >= 100)
                mainView.ProgressBar.EndProgressBar();
        }

        public void UpdateProgressAlert(float percentage, string text)
        {
            if (mainView.ProgressBar == null)
                return;

            mainView.ProgressBar.StartProgressBar();
            mainView.ProgressBar.UpdateValueAlert(percentage, text);
        }



        // Added to avoid UI state conflicts.

        //2D
        public UIBindableBool ShowGeometry2D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowMask2D { get; set; } = new UIBindableBool();
        //3D geo
        public UIBindableBool ShowMaskVR3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowMaskVRTransparent3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowGeometryVR3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowCrossSection3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowSliceOn3D { get; set; } = new UIBindableBool();

        //3D flow
        public UIBindableBool ShowVelocityVolume { get; set; } = new UIBindableBool();
        public UIBindableBool ShowStreamline3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowWSS { get; set; } = new UIBindableBool();

        public UIBindableBool ShowTAWSS { get; set; } = new UIBindableBool();
        public UIBindableBool ShowWall3D { get; set; } = new UIBindableBool();
        public UIBindableBool ShowPressure { get; set; } = new UIBindableBool();

        //public bool ShowWSS
        //{
        //    get => mainView.CheckBoxShowWSS.isOn;
        //    set => mainView.CheckBoxShowWSS.isOn = value;
        //}
        //public bool ShowMaskVR3D
        //{
        //    get => mainView.CheckBoxShowMaskVR3D.isOn;
        //    set => mainView.CheckBoxShowMaskVR3D.isOn = value;
        //}
        //public bool ShowMaskVRTransparent3D
        //{
        //    get => mainView.CheckBoxShowMaskVRTransparent3D.isOn;
        //    set => mainView.CheckBoxShowMaskVRTransparent3D.isOn = value;
        //}
        //public bool ShowGeometryVR3D
        //{
        //    get => mainView.CheckBoxShowGeometryVR3D.isOn;
        //    set => mainView.CheckBoxShowGeometryVR3D.isOn = value;
        //}
        //public bool ShowCrossSection3D
        //{
        //    get => mainView.CheckBoxShowCrossSection3D.isOn;
        //    set => mainView.CheckBoxShowCrossSection3D.isOn = value;
        //}
        //public bool ShowSliceOn3D
        //{
        //    get => mainView.CheckBoxShowSliceOn3D.isOn;
        //    set => mainView.CheckBoxShowSliceOn3D.isOn = value;
        //}
        //public bool ShowSurface3D
        //{
        //    get => mainView.CheckBoxShowSurface3D.isOn;
        //    set => mainView.CheckBoxShowSurface3D.isOn = value;
        //}
        //public bool ShowVelocityVolume
        //{
        //    get => false;
        //}
        //public bool ShowStreamline3D
        //{
        //    get => mainView.CheckBoxShowStreamline3D.isOn;
        //    set => mainView.CheckBoxShowStreamline3D.isOn = value;
        //}
        //public bool ShowWall3D
        //{
        //    get => mainView.CheckBoxShowWall3D.isOn;
        //    set => mainView.CheckBoxShowWall3D.isOn = value;
        //}


        public void ReadITFlow() => ProjectProcessor.ReadITFlow();
        // Added to avoid UI state conflicts.
                // Temporary UI blocker.
        public void ShowUIBlocker() => iTSurgery.UI.UIBlocker.Show();
        public void HideUIBlocker() => iTSurgery.UI.UIBlocker.Hide();
        public IEnumerator HideUIBlockerAfterFrames(int frames) =>iTSurgery.UI.UIBlocker.HideAfterFrames(frames);
    }

    /// <summary>
    /// Helper class that simplifies binding toggles to a shared boolean value.
    /// Changing one toggle propagates the value to every bound toggle and the view-model.
    /// </summary>

    public class UIBindableBool
    {
        private bool _value = false;
        public bool Value
        {
            get => _value;
            set
            {
                _value = value;
                foreach (var t in BindedToggles)
                    t.SetIsOnWithoutNotify(value);
            }
        }
        public List<UnityEngine.UI.Toggle> BindedToggles;
        public void Bind(UnityEngine.UI.Toggle toggle)
        {
            // Update the value when the toggle changes.
            toggle.onValueChanged.AddListener((b) => Value = b);

            // Apply the current value back to the toggle.
            if (BindedToggles == null)
                BindedToggles = new List<UnityEngine.UI.Toggle>();
            if (toggle != null)
                BindedToggles.Add(toggle);
            Value = toggle.isOn;
        }
        public static implicit operator bool(UIBindableBool b)
        {
            if (b == null)
                return false;
            return b.Value;
        }
    }
}




