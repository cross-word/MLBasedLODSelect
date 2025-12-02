#include "MLViewExtension.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "MLBasedLODSelector.h"

void FMLViewExtension::BeginRenderViewFamily(FSceneViewFamily& InViewFamily)
{
    UWorld* World = InViewFamily.Scene ? InViewFamily.Scene->GetWorld() : nullptr;
    if (!World) return;

    if (InViewFamily.Views.Num() == 0)
    {
        return;
    }

    const FSceneView* SceneView = InViewFamily.Views[0];
    // FMinimalViewInfo
    FMinimalViewInfo ViewInfo;
    {
        ViewInfo.Location = SceneView->ViewLocation;
        ViewInfo.Rotation = SceneView->ViewRotation;
        ViewInfo.FOV = SceneView->FOV;
    }
    IMLBasedLODSelectorModule::GetMLManager()->UpdateCameraInfo(World, ViewInfo);
}