#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "CaptureActor.generated.h"

class USceneCaptureComponent2D;
class UTextureRenderTarget2D;

/**
  ACaptureActor
  Capture screens by LOD with SceneCaptureComponent2D  
  .csv Logging with UDataLogger
 */
UCLASS()
class MLBASEDLODSELECTOR_API ACaptureActor : public AActor
{
    GENERATED_BODY()

public:
    ACaptureActor();

    static ACaptureActor& Get();

    // SceneCaptureComponent
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Capture")
    USceneCaptureComponent2D* SceneCapture;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Capture")
    int32 MaxLOD = 5;

    UFUNCTION(BlueprintCallable, Category = "Capture")
    void CaptureAndLogMultipleLOD();

    virtual void BeginPlay() override;

protected:
    virtual void Tick(float DeltaSeconds) override;

private:
    // do capture
    void SaveRenderTargetToDisk(UTextureRenderTarget2D* RT, const FString& FullFilePath);
    TSharedPtr<TFunction<void(int32)>> CaptureLODRecursive;
    float TotalTime = 0.0f;
    float SceneTime = 0.0f;
};