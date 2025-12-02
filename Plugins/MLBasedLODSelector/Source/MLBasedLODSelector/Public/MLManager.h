#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "Containers/Ticker.h"
#include <onnxruntime_cxx_api.h>
#include "Async/Async.h"
#include "HAL/ThreadSafeBool.h"
#include "Containers/Queue.h"

#include "MLManager.generated.h"

/*
   ML model load/unload through onnxruntime.
 */

struct FInferenceResult
{
    TMap<TWeakObjectPtr<AActor>, int32> NewLODMap;
};

struct FCachedMeshStats   //cach preprocessing values
{
   int32 NumTriangles = 0;
   int32 NumMaterials = 0;
   float MemoryMB = 0.f;
};
struct FPreparedFeat 
{ 
    AActor* Actor; float Dist; float Screen; FCachedMeshStats Stats; 
};

UCLASS()
class MLBASEDLODSELECTOR_API UMLManager : public UObject
{
    GENERATED_BODY()

public:
    void InitializeModel();
    void ShutdownModel();
    TArray<TWeakObjectPtr<AActor>> CandidateList;   // actor which enter the scene
    TSet<TWeakObjectPtr<AActor>>   VisibleSet;     // actor which is visible in current frame

    void UpdateCameraInfo(UWorld* InWorld, const FMinimalViewInfo& InViewInfo);
    bool TickInference(float DeltaTime);

    void RegisterCandidate(AActor* Actor) { CandidateList.Add(Actor); }
    void UnregisterCandidate(AActor* Actor) { CandidateList.Remove(Actor); }

    FCriticalSection ResultCS;
    TQueue<FInferenceResult, EQueueMode::Mpsc> ResultQueue;
    TAtomic<bool> bJobRunning{ false };
    TAtomic<bool> bShuttingDown{ false };

    int32 MaxLODChangesPerFrame = 20;
    int32 RoundRobinIndex = 0;
    TQueue<TPair<TWeakObjectPtr<AActor>, int32>, EQueueMode::Mpsc> PendingLODQueue;
    float HysteresisSec = 0.5f;
    TMap<TWeakObjectPtr<AActor>, double> LastChangeTime;


private:
    Ort::Env* EnvInstance = nullptr;
    Ort::Session* ModelSession = nullptr;

    FTSTicker::FDelegateHandle TickHandle;
    float TimeAccumulator = 0.0f;
    float InferenceInterval = 0.5f; // LOD update frequency

    TMap<TWeakObjectPtr<AActor>, FCachedMeshStats> CachedStats;
    UWorld* CachedWorld = nullptr;
    FMinimalViewInfo CachedViewInfo;
    TMap<TWeakObjectPtr<AActor>, int32> LastLODMap;

    void RunInferenceForActors(const TArray<AActor*>& Actors);
    void RunInference_BgThread(FInferenceResult& Out);
    void ApplyResults();

    void StartAsyncInference(const TArray<FPreparedFeat>& Batch);
    FCachedMeshStats & GetCachedStats(AActor * Actor);
};