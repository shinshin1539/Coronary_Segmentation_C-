using iTSurgery.CardioFlowDesignFramework.Unity;
using iTSurgery.CardioFlowDesignFramework.Unity.Graphics;
using iTSurgery.iTSurgFramework;
using iTSurgery.iTSurgModels;
using iTSurgery.SubScenes;
using iTSurgery.UI.Toggles;
using System.Collections.Generic;
using System.ComponentModel;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace iTSurgery.iTSurgManagers.Processors
{
    public class MainView : SingletonMonoBehaviour<MainView>
    {
        private MainViewModel viewModel => MainViewModel.Instance;
        public iTSPreModel model { get => iTSPreModel.Instance; }

        ////////////////////////Layer UI////////////////
        public GameObject LayersBox;
        public GameObject TreeLayerUnitPrefab;

        ////////////iTSurgery Essential Objects///////////////////
        public ViewTarget2DGPU ViewTarget2D;
        public ViewTarget3D ViewTarget3D;
        public CameraControl CameraControl3D;
        public CameraControl CameraControl2D;
        public RawImgMouseControl MouseControl2D;
        public RawImgMouseControl MouseControl3D;

        /////////////// Input from UI /////////////////////////

        //toggleの名称はcheckBoxへ変更。マージのため下の方に追加
        public Slider WALLTransparentSlider;
        public TMP_InputField StreamlineMinInputField;
        public TMP_InputField StreamlineMaxInputField;
        public TMP_InputField PressureMinInputField;
        public TMP_InputField PressureMaxInputField;
        public TMP_InputField WSSMaxInputField;
        public TMP_InputField WSSMinInputField;

        public TextMeshProUGUI CurrentPhaseText;
        public TextMeshProUGUI TitleBarText; 
        public LoadingIndicator LoadingIndicator3D;
        public Slider SliderWW;
        public Slider SliderWL;
        public Slider SliderSlice;
        public GameObject FlowViewTypeBlock;

        //3D Draw

        public Slider SliderLighting3D;
        [Header("Background-Color Button")]
        public Button ChangeBGButton;

     

        //2D draw
        //Check Boxの情報のルート変更

        [Header("対象ボタンのタグ名")]
        [SerializeField] private string buttonTag = "Flow Button";

        /// <summary>
        /// 外部からtrueに設定すると、TaggedButtonEnablerが管理する
        /// すべてのボタンが有効化される (interactable = true)。
        /// falseに設定すると、無効化される。
        /// </summary>
        public bool EnableButtons
        {
            get => enableButtons;
            set
            {
                enableButtons = value;
                UpdateButtonInteractable();
            }
        }

        // 実際のフラグの中身
        private bool enableButtons = false;

        // NEW — track whether BG is currently white
private bool isBgWhite = false;

        // タグで見つけたボタンを格納するリスト
        private List<Button> taggedButtons = new List<Button>();
        public Button RegistrationButton;

        private ProgressBar _progressBar;
        public ProgressBar ProgressBar
        {
            get
            {
                if (_progressBar == null)
                {
                    var pBarObj = GameObject.Find("ProgressBar");
                    if (pBarObj != null)
                        _progressBar = pBarObj.GetComponent<ProgressBar>();
                }
                return _progressBar;
            }
        }

        private void Awake()
        {
            this.MouseControl2D.OnTextureChanged += new System.Action(() =>
            {
                ViewTarget2D.Redraw();
            });
            this.MouseControl3D.OnTextureChanged += new System.Action(() =>
            {
                ViewTarget3D.Redraw();
            });

        }
        private async Task InitializeLibraryAsync()
        {
            await LibraryLoader.Instance.InitializationTask;
        }

      


        //Update the ranges of the flow visualization UI elements based on min/max values
        public void UpdateMetricRangeTextFields(Dictionary<string, (float min, float max)> extrema)
        {

            //StreamlineMinInputField
            StreamlineMinInputField = GameObject.Find("StreamlineMinInputField").GetComponent<TMP_InputField>();
            if (StreamlineMinInputField != null)
            {
                var slMinGoTexComp = StreamlineMinInputField.GetComponent<TMP_InputField>();

                if (slMinGoTexComp != null)
                {
                    slMinGoTexComp.text = extrema["Velocity"].min.ToString("0.0");
                }
            }
            else
            {
                Debug.LogError("StreamlineMinInputField: null");
            }

            //StreamlineMaxInputField
            StreamlineMaxInputField = GameObject.Find("StreamlineMaxInputField").GetComponent<TMP_InputField>();
            if (StreamlineMaxInputField != null)
            {
                var slMaxGoTexComp = StreamlineMaxInputField.GetComponent<TMP_InputField>();
                if (slMaxGoTexComp != null)
                {
                    slMaxGoTexComp.text = extrema["Velocity"].max.ToString("0.0");
                }

            }
            else
            {
                Debug.LogError("StreamlineMaxInputField: null");
            }

            // PressureMinInputField
            var pMinGO = GameObject.Find("PressureMinInputField");
            if (pMinGO != null)
            {
                var pMinGoTexComp = pMinGO.GetComponent<TMP_InputField>();
                if (pMinGoTexComp != null)
                {
                    pMinGoTexComp.text = UnitConversions.PaOverBloodDensityToMmHg(extrema["Pressure"].min).ToString("0.0");
                }
            }
            else
            {
                Debug.LogError("PressureMinInputField: null");
            }

            // PressureMaxInputField
            var pMaxGO = GameObject.Find("PressureMaxInputField");
            if (pMaxGO != null)
            {
                var pMaxGoTexComp = pMaxGO.GetComponent<TMP_InputField>();
                if (pMaxGoTexComp != null)
                {
                    pMaxGoTexComp.text = UnitConversions.PaOverBloodDensityToMmHg(extrema["Pressure"].max).ToString("0.0");
                }
            }
            else
            {
                Debug.LogError("PressureMaxInputField: null");
            }

            // WSSMinInputField
            var wssMinGO = GameObject.Find("WSSMinInputField");
            if (wssMinGO != null)
            {
                var wssMinGoTexComp = wssMinGO.GetComponent<TMP_InputField>();
                if (wssMinGoTexComp != null)
                {
                    wssMinGoTexComp.text = UnitConversions.PaOverBloodDensityToPa(extrema["WSS"].min).ToString("0.0");
                }
            }
            else
            {
                Debug.LogError("WSSMinInputField: null");
            }

            // WSSMaxInputField
            var wssMaxGO = GameObject.Find("WSSMaxInputField");
            if (wssMaxGO != null)
            {
                var wssMaxGoTexComp = wssMaxGO.GetComponent<TMP_InputField>();
                if (wssMaxGoTexComp != null)
                {
                    wssMaxGoTexComp.text = UnitConversions.PaOverBloodDensityToPa(extrema["WSS"].max).ToString("0.0");
                }
            }
            else
            {
                Debug.LogError("WSSMaxInputField: null");
            }
        }

        private void UpdateFlowVisualizeValues()
        {
            WALLTransparentSlider = GameObject.Find("WALLTransparentSlider").GetComponent<Slider>();
            if (WALLTransparentSlider != null)
            {
                viewModel.UpdateWallTransparency(WALLTransparentSlider.value);
                WALLTransparentSlider.onValueChanged.AddListener(viewModel.UpdateWallTransparency);
            }
            else
            {
                Debug.LogError("WALLTransparentSlider: null");
            }


            StreamlineMinInputField
                = GameObject.Find("StreamlineMinInputField").GetComponent<TMP_InputField>();
            if (StreamlineMinInputField != null)
            {
                var slMinGoTexComp = StreamlineMinInputField.GetComponent<TMP_InputField>();
                if (slMinGoTexComp != null)
                {
                    viewModel.UpdateStreamlineMin(slMinGoTexComp.text);
                }
                StreamlineMinInputField.onEndEdit.AddListener(viewModel.UpdateStreamlineMin);
            }
            else
            {
                Debug.LogError("StreamlineMinInputField: null");
            }

            StreamlineMaxInputField
                = GameObject.Find("StreamlineMaxInputField").GetComponent<TMP_InputField>();
            if (StreamlineMaxInputField != null)
            {
                var slMaxGoTexComp = StreamlineMaxInputField.GetComponent<TMP_InputField>();
                if (slMaxGoTexComp != null)
                {
                    viewModel.UpdateStreamlineMax(slMaxGoTexComp.text);
                }
                StreamlineMaxInputField.onEndEdit.AddListener(viewModel.UpdateStreamlineMax);
            }
            else
            {
                Debug.LogError("StreamlineMaxInputField: null");
            }

            // PressureMinInputField
            var pMinGO = GameObject.Find("PressureMinInputField");
            if (pMinGO != null)
            {
                var pMinGoTexComp = pMinGO.GetComponent<TMP_InputField>();
                if (pMinGoTexComp != null)
                {
                    viewModel.UpdatePressureMin(pMinGoTexComp.text);
                }
                PressureMinInputField.onEndEdit.AddListener(viewModel.UpdatePressureMin);
            }
            else
            {
                Debug.LogError("PressureMinInputField: null");
            }

            // PressureMaxInputField
            var pMaxGO = GameObject.Find("PressureMaxInputField");
            if (pMaxGO != null)
            {
                var pMaxGoTexComp = pMaxGO.GetComponent<TMP_InputField>();
                if (pMaxGoTexComp != null)
                {
                    viewModel.UpdatePressureMax(pMaxGoTexComp.text);
                }
                PressureMaxInputField.onEndEdit.AddListener(viewModel.UpdatePressureMax);
            }
            else
            {
                Debug.LogError("PressureMaxInputField: null");
            }

            // WSSMinInputField
            var wssMinGO = GameObject.Find("WSSMinInputField");
            if (wssMinGO != null)
            {
                var wssMinGoTexComp = wssMinGO.GetComponent<TMP_InputField>();
                if (wssMinGoTexComp != null)
                {
                    viewModel.UpdateWSSMin(wssMinGoTexComp.text);
                }
                WSSMinInputField.onEndEdit.AddListener(viewModel.UpdateWSSMin);
            }
            else
            {
                Debug.LogError("WSSMinInputField: null");
            }

            // WSSMaxInputField
            var wssMaxGO = GameObject.Find("WSSMaxInputField");
            if (wssMaxGO != null)
            {
                var wssMaxGoTexComp = wssMaxGO.GetComponent<TMP_InputField>();
                if (wssMaxGoTexComp != null)
                {
                    viewModel.UpdateWSSMax(wssMaxGoTexComp.text);
                }
                WSSMaxInputField.onEndEdit.AddListener(viewModel.UpdateWSSMax);
            }
            else
            {
                Debug.LogError("WSSMaxInputField: null");
            }
        }

        //Ribbon Files
        public void OnSaveProjectSameNameButtonClicked() => viewModel.SaveProjectSameName();
        public void OnImportDICOMButtonClicked() => viewModel.ImportDicom();
        public void OnOpenProjectButtonClicked() => viewModel.OpenProject();
        public void OnimportNiftiButtonClicked() => viewModel.ImportNifti();
        public void OnImportFlowDataButtonClicked() => viewModel.ImportFlowData();
        public void OnSaveProjectButtonClicked() => viewModel.SaveProject();
        public void OnTestImportMaskButtonClicked() => viewModel.TestImportMask();

        public void OnTestImportSTLButtonClicked() => viewModel.TestImportSTL();
        public void OnTestExportMaskButtonClicked() => viewModel.TestExportMask();

        //Ribbon Segmentation
        public void OnStartThresholdButtonClicked() => viewModel.StartThreshold();
        public void OnStartSmartRGButtonClicked() => viewModel.StartSmartRG();
        public void OnDebugSmoothMaskButtonClicked() => viewModel.DebugSmoothMask();
        public void OnDebugDilateButtonClicked() => viewModel.DebugDilate();
        public void OnDebugErosionButtonClicked() => viewModel.DebugErosion();
        public void OnCleanUpButtonClicked() => viewModel.CleanUp();

        public void OnCoronarySegmentationButtonClicked() => viewModel.StartCoronarySegmentation();

        //Ribbon Modeling

        //Ribbon Export
        public void OnExportMovie3DButtonClicked() => viewModel.ExportMovie3D();

        public void OnExportScreenShot3DButtonClicked() => viewModel.ExportScreenShot3D();

        public void OnExportNiftiClicked() => viewModel.ExportNifti();


        /// Called when the user clicks the Change BG Color button.
        /// Switches the 3D view’s camera to a solid white background.
        public void OnChange3DBGColorClicked()
        {
            Camera cam = CameraControl3D.MainCam;
            if (cam == null)
            {
                Debug.LogError("No Camera found on the CameraControl3D!");
                return;
            }

            // Toggle between white and black
            if (!isBgWhite)
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = Color.white;
                isBgWhite = true;
            }
            else
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = Color.black;
                isBgWhite = false;
            }

            ViewTarget3D.Redraw();
        }

        //Toolbar 2D
        public void OnStartSweepButtonClicked() => viewModel.StartSweep();
        public void OnStartMaskDrawButtonClicked() => viewModel.StartMaskDraw();
        public void OnStartMeasureLengthButtonClicked() => viewModel.StartMeasureLength();
        public void OnStartSmartBrushButtonClicked() => viewModel.StartSmartBrush();
        public void OnPickPressureButtonClicked() => viewModel.StartMeasureWallMetricsAndTogglePressure();
        public void OnPickWSSButtonClicked() => viewModel.StartMeasureWallMetricsAndToggleWSS();

        public void OnPickTAWSSButtonClicked() => viewModel.StartMeasureWallMetricsAndToggleTAWSS();

        //Toolbar 3D
        public void OnStartMaskErase3DButtonClicked() => viewModel.StartMaskErase3D();
        public void OnStartSculptButtonClicked() => viewModel.StartSculpt();
        public void OnStartConduitButtonClicked() => viewModel.StartConduit();
        public void OnStartFlowRateButtonClicked() => viewModel.StartFlowRate();

        public void OnStartSculpt_DrawEraseButtonClicked() => viewModel.StartSculpt_DrawErase();
        public void OnStartSculpt_FillScrapeButtonClicked() => viewModel.StartSculpt_FillScrape();
        public void OnStartSculpt_SmoothButtonClicked() => viewModel.StartSculpt_Smooth();
        public void OnStartSculpt_GrabButtonClicked() => viewModel.StartSculpt_Grab();
        public void OnStartMPR3DClicked() => viewModel.StartMPR3D();

        public void OnStartRGEraseButtonClicked() => viewModel.StartRGErase();
        public void OnStartBoundaryDefinitionButtonClicked() => SceneSwitcher.LoadSubScene("BoundaryCondition");
        public void OnStartPlaneDefinitionButtonClicked() => viewModel.StartPlaneDefinition();
        public void OnStartPathlineButtonClicked() => viewModel.StartPathline();
        public void OnStartSmartRGThinButtonClicked() => viewModel.StartSmartRGThin();

        //Main toolbar
        public void OnUndoButtonClicked() => viewModel.Undo();
        public void OnRedoButtonClicked() => viewModel.Redo();
        public void OnAddNewMaskButtonClicked() => viewModel.AddNewMask();
        public void OnAddCopiedMaskButtonClicked() => viewModel.AddCopiedMask();
        public void OnForwardPhaseButtonClicked() => viewModel.ForwardPhase();
        public void OnBackwardPhaseButtonClicked() => viewModel.BackwardPhase();
        public void OnPlayStopAnimationButtonClicked() => viewModel.PlayStopAnimation();

        //3D View buttons
        public void OnSwitchShadingButtonClicked() => viewModel.SwitchShading();
        public void OnSwitchRotationClicked() => viewModel.ZAxisRotation = !viewModel.ZAxisRotation;
        public void OnSwitchCamera3DTop() => CameraControl3D.SetCameraTop();
        public void OnSwitchCamera3DFront() => CameraControl3D.SetCameraFront();
        public void OnSwitchCamera3DSide() => CameraControl3D.SetCameraSide();
        public void OnSwitchCamera3DReset() => CameraControl3D.InitCamera(model.Geo);
        //Debug buttons.
        public void OnDebugReloadVRButtonClicked() => viewModel.DebugReloadVR();
        public void OnCalculateEnergyLossButtonClicked() => viewModel.CalculateEnergyLoss();

        public void OnDebugMaskReconvertButtonClicked() => viewModel.DebugMaskReconvert();
        // UI トグル
        //ThresholdProcessor
        public void SetThresholdExtend(bool isOn)
        {
            // MainViewModel 経由で ThresholdExtend を設定
            if (viewModel != null)
            {
                viewModel.SetThresholdExtend(isOn);
            }
        }
        public void OnThresholdOKButtonClicked() => viewModel.OnThresholdOkButtonClicked();
        public void OnThresholdCancelButtonClicked() => viewModel.OnThresholdCancelButtonClicked();

        //ConduitProcessor
        public void OnConduitSizeValueChanged(string rad) => viewModel.UpdateConduitSize(rad);
        public void OnConduitBakeClicked() => viewModel.OnCouduitBake();
        public void OnConduitClearLineClicked() => viewModel.OnConduitClearLine();
        public void OnConduitEndProcessClicked() => viewModel.OnConduitEndProcess();

        //SculptProcessor
        public void OnSculptDrawEraseClicked() => viewModel.OnSculptDrawErase();
        public void OnSculptFillScrapeClicked() => viewModel.OnSculptFillScrape();
        public void OnSculptSmoothClicked() => viewModel.OnSculptSmooth();
        public void OnSculptFitClicked() => viewModel.OnSculptFit();
        public void OnSculptGrabClicked() => viewModel.OnSculptGrab();
        public void OnSculptEndProcessClicked() => viewModel.OnSculptEndProcess();
        public void UpdateBrushStrength(float value) => viewModel.UpdateBrushStrength(value);

        //SmartRGProcessor
        public void OnSmartRGSelectDrawModeClicked() => viewModel.OnSmartRGSelectDrawMode();
        public void OnSmartRGSelectEraseModeClicked() => viewModel.OnSmartRGSelectEraseMode();
        public void OnSmartRGApplyRemoveClicked() => viewModel.OnSmartRGApplyRemove();
        public void OnSmartRGApplyReverseClicked() => viewModel.OnSmartRGApplyReverse();
        public void OnSmartRGCancelClicked() => viewModel.OnSmartRGCancel();

        //RGEraseProcessor
        public void OnRGEraseApplyClicked() => viewModel.OnRGEraseApply();
        public void OnRGEraseReverseClicked() => viewModel.OnRGEraseReverse();
        public void OnRGEraseCancelClicked() => viewModel.OnRGEraseCancel();

        //PathlineProcessor
        public void OnPathlineSetRedClicked() => viewModel.OnPathlineSetRed();
        public void OnPathlineSetBlueClicked() => viewModel.OnPathlineSetBlue();
        public void OnPathlineSetGreenClicked() => viewModel.OnPathlineSetGreen();
        public void OnPathlineSetYellowClicked() => viewModel.OnPathlineSetYellow();
        public void OnPathlineClearClicked() => viewModel.OnPathlineClear();
        public void OnpathlineResetPathlineClicked() => viewModel.OnPathlineResetPathline();

        //StreamlinePlaneProcessor
        public void OnStreamlinePlaneSetRedClicked() => viewModel.OnStreamlinePlaneSetRed();
        public void OnStreamlinePlaneSetBlueClicked() => viewModel.OnStreamlinePlaneSetBlue();
        public void OnStreamlinePlaneSetGreenClicked() => viewModel.OnStreamlinePlaneSetGreen();
        public void OnStreamlinePlaneSetYellowClicked() => viewModel.OnStreamlinePlaneSetYellow();
        public void OnStreamlinePlaneClearClicked() => viewModel.OnStreamlinePlaneClear();

        //SmartBrushProcessor
        public void OnSmartBrushSelectDrawModeClicked() => viewModel.OnSmartBrushSelectDrawMode();
        public void OnSmartBrushSelectEraseModeClicked() => viewModel.OnSmartBrushSelectEraseMode();
        public void OnSmartBrushApplyDrawClicked() => viewModel.OnSmartBrushApplyDraw();
        public void OnSmartBrushApplyReverseClicked() => viewModel.OnSmartBrushApplyReverse();
        public void OnSmartBrushCancelClicked() => viewModel.OnSmartBrushCancel();

        // MaskEditProcessor
        public void OnMaskEditDrawModeClicked() => viewModel.OnMaskEditDrawMode();
        public void OnMaskEditEraseModeClicked() => viewModel.OnMaskEditEraseMode();
        public void OnMaskEditEndClicked() => viewModel.OnMaskEditEnd();
        public void OnMaskEditBrushSizeChanged(float size) => viewModel.OnMaskEditBrushSizeChanged(size);

        // SweepProcessor
        public void OnSweepDrawClicked() => viewModel.OnSweepDrawClicked();
        public void OnSweepEraseClicked() => viewModel.OnSweepEraseClicked();
        public void OnSweepEndClicked() => viewModel.OnSweepEnd();
        public void OnSweepCleanClicked() => viewModel.OnSweepCleanClicked();
        public void OnSweepBrushSizeChanged(float size) => viewModel.OnSweepBrushSizeChanged(size);


        //Debug Functions
        public void OnDebugContiousRedrawClicked() => viewModel.OnContinuousRedraw();

        private void Update()
        {
            if (viewModel.UtilityProcessor.continuousRedraw)
                viewModel.ViewTarget3D.Redraw();
            PerformShortcutKeysCommand();
        }

        private void PerformShortcutKeysCommand()
        {
            if (Input.GetKey(KeyCode.LeftControl) && Input.GetKeyDown(KeyCode.Z))
            {
                viewModel.UtilityProcessor.Undo();
            }
            else if (Input.GetKey(KeyCode.LeftControl) && Input.GetKeyDown(KeyCode.S))
            {
                viewModel.SaveProject();
            }
        }



        //宮崎追加分　マージ後に適切な場所に移してください。

        //2d
        public Toggle CheckBoxShowGeometry2D;
        public Toggle CheckBoxShowMask2D;

        public Toggle CheckBoxShowGeometry2DSC;
        public Toggle CheckBoxShowMask2DSC;

        //3d
        public Toggle CheckBoxShowStreamline3D;
        public Toggle CheckBoxShowWall3D;
        public Toggle CheckBoxShowPressure;
        public Toggle CheckBoxShowWSS;
        public Toggle CheckBoxShowTAWSS;
        public Toggle CheckBoxShowMaskVR3D;
        public Toggle CheckBoxShowMaskVRTransparent3D;
        public Toggle CheckBoxShowGeometryVR3D;
        public Toggle CheckBoxShowCrossSection3D;
        public Toggle CheckBoxShowSliceOn3D;
        public Toggle CheckBoxShowSurface3D;

        public Toggle CheckBoxShowGeometryVR3DSC;
        public Toggle CheckBoxShowMaskVR3DSC;
        public Toggle CheckBoxShowMaskVRTransparent3DSC;
        public Toggle CheckBoxShowSliceOn3DSC;
        public Toggle CheckBoxShowCrossSection3DSC;

        public Toggle CheckBoxShowSurface3DSC;
        public Toggle CheckBoxShowStreamline3DSC;
        public Toggle CheckBoxShowWall3DSC;

        public void ButtonReadITFlowClicked()
        {
            viewModel.ReadITFlow();
        }
        private async void Start()
        {
            try
            {
                await InitializeLibraryAsync();
            }
            catch (System.Exception ex)
            {
                Debug.LogError(
                    $"Error during Library initialization: {ex.Message}\n{ex.StackTrace}"
                );
                return;
            }
            viewModel.InitializeUIs();
            InitializeCheckBoxEvents();
            if (ChangeBGButton != null)
            {
                ChangeBGButton.interactable = true;
                ChangeBGButton.onClick.AddListener(OnChange3DBGColorClicked);
            }
            else
            {
                Debug.LogWarning("ChangeBGButton not assigned in Inspector!");
            }


            // 指定タグを持つオブジェクトをすべて探す
            GameObject[] buttonObjs = GameObject.FindGameObjectsWithTag(buttonTag);
            foreach (GameObject obj in buttonObjs)
            {
                // Button コンポーネントを取得
                Button btn = obj.GetComponent<Button>();
                if (btn != null)
                {
                    taggedButtons.Add(btn);
                }
            }

            // 初期状態に応じた設定を反映
            UpdateButtonInteractable();
            viewModel.PropertyChanged += ViewModel_PropertyChanged;
            EnableButtons = viewModel.CanOperateButtons;
        }
        private void ViewModel_PropertyChanged(object sender, PropertyChangedEventArgs e)
        {
            if (e.PropertyName == nameof(MainViewModel.CanOperateButtons))
            {
                EnableButtons = viewModel.CanOperateButtons;
            }
            if (e.PropertyName == nameof(MainViewModel.IsFlowUIVisible))
            {
                if (FlowViewTypeBlock != null)
                    FlowViewTypeBlock.SetActive(viewModel.IsFlowUIVisible);
                UpdateFlowVisualizeValues();
            }
            if (e.PropertyName == nameof(MainViewModel.CanRegister))
            {
                RegistrationButton.interactable = viewModel.CanRegister;
            }
        }
        private void UpdateButtonInteractable()
        {
            foreach (Button btn in taggedButtons)
            {
                btn.interactable = enableButtons;
            }
        }
        private void InitializeCheckBoxEvents()
        {
            //3d ct
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowGeometryVR3D, CheckBoxShowGeometryVR3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowMaskVR3D, CheckBoxShowMaskVR3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowSliceOn3D, CheckBoxShowSliceOn3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowCrossSection3D, CheckBoxShowCrossSection3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowMaskVRTransparent3D, CheckBoxShowMaskVRTransparent3D);

            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowGeometryVR3D, CheckBoxShowGeometryVR3DSC);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowMaskVR3D, CheckBoxShowMaskVR3DSC);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowSliceOn3D, CheckBoxShowSliceOn3DSC);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowCrossSection3D, CheckBoxShowCrossSection3DSC);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowMaskVRTransparent3D, CheckBoxShowMaskVRTransparent3DSC);

            //3d flow
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowStreamline3D, CheckBoxShowStreamline3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowWall3D, CheckBoxShowWall3D);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowPressure, CheckBoxShowPressure);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowWSS, CheckBoxShowWSS);
            BindAndAddListenerRedraw3DToCheckbox(viewModel.ShowTAWSS, CheckBoxShowTAWSS);

            //2d ct
            BindAndAddListenerRedraw2DToCheckbox(viewModel.ShowGeometry2D, CheckBoxShowGeometry2D);
            BindAndAddListenerRedraw2DToCheckbox(viewModel.ShowMask2D, CheckBoxShowMask2D);

            BindAndAddListenerRedraw2DToCheckbox(viewModel.ShowGeometry2D, CheckBoxShowGeometry2DSC);
            BindAndAddListenerRedraw2DToCheckbox(viewModel.ShowMask2D, CheckBoxShowMask2DSC);
        }
        private void BindAndAddListenerRedraw2DToCheckbox(UIBindableBool b, UnityEngine.UI.Toggle tgl)
        {
            b.Bind(tgl);
            tgl.onValueChanged.AddListener((b) => ViewTarget2D.Redraw());
        }
        private void BindAndAddListenerRedraw3DToCheckbox(UIBindableBool b, UnityEngine.UI.Toggle tgl)
        {
            b.Bind(tgl);
            tgl.onValueChanged.AddListener((b) => ViewTarget3D.Redraw());
        }

        //宮崎追加分ここまで
    }
}
