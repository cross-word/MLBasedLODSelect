#pragma once

#include "CoreMinimal.h"
#include "SceneViewExtension.h"

/*
 inherit FSceneViewExtensionBase to revise rendering pipeline.
 update datas necessary for the machine learning model's inference.
 cite: https://dev.epicgames.com/community/learning/knowledge-base/0ql6/unreal-engine-using-sceneviewextension-to-extend-the-rendering-system?locale=de-de&locale=ko-kr
*/
class FMLViewExtension : public FSceneViewExtensionBase
{
public:
    FMLViewExtension(const FAutoRegister& AutoReg) 
        : FSceneViewExtensionBase(AutoReg) {}

    // ISceneViewExtension interface
    virtual void BeginRenderViewFamily(FSceneViewFamily& InViewFamily) override;
    virtual void SetupViewFamily(FSceneViewFamily& InViewFamily) override {}
    virtual void SetupView(FSceneViewFamily& InViewFamily, FSceneView& InView) override {}
    virtual void PreRenderViewFamily_RenderThread(FRDGBuilder& GraphBuilder, FSceneViewFamily& ViewFamily) override {}
    virtual void PreRenderView_RenderThread(FRDGBuilder& GraphBuilder, FSceneView& InView) override {}
};