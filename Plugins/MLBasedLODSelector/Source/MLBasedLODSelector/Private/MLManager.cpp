#include "MLManager.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "MLInferenceHelper.h"
#include "EngineUtils.h"
#include "Kismet/GameplayStatics.h"
#include "Interfaces/IPluginManager.h"

void UMLManager::InitializeModel()
{
    EnvInstance = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "ONNXModel");
    Ort::SessionOptions session_options;
    //session_options.SetIntraOpNumThreads(1);
    OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);

    FString ModelPath = FPaths::Combine(IPluginManager::Get().FindPlugin(TEXT("MLBasedLODSelector"))->GetContentDir(), TEXT("model.onnx"));
    ModelPath = FPaths::ConvertRelativePathToFull(ModelPath);
    std::wstring WPath(*ModelPath);
    try {
        ModelSession = new Ort::Session(*EnvInstance, WPath.c_str(), session_options);
    }
    catch (const Ort::Exception&) {
        delete EnvInstance; EnvInstance = nullptr;
        return;
    }

    //Tick for frame calculation and model reference resource update
    if (GEngine)
    {
        TickHandle = FTSTicker::GetCoreTicker().AddTicker(
            FTickerDelegate::CreateUObject(this, &UMLManager::TickInference)
        );
    }
}

void UMLManager::ShutdownModel()
{
    bShuttingDown = true;
    while (bJobRunning)
    {
        FPlatformProcess::Sleep(0.01f);
    }
    if (ModelSession)
    {
        delete ModelSession;
        ModelSession = nullptr;
    }
    FTSTicker::GetCoreTicker().RemoveTicker(TickHandle);
    if (EnvInstance)
    {
        delete EnvInstance;
        EnvInstance = nullptr;
    }
}

void UMLManager::UpdateCameraInfo(UWorld* InWorld, const FMinimalViewInfo& InViewInfo)
{
    CachedWorld = InWorld;
    CachedViewInfo = InViewInfo;
}

/*
  check deltaTime to decide to calculate LOD or not
  if it need to calculate, push actors that camera can see
*/
bool UMLManager::TickInference(float DeltaTime)
{
    if (bShuttingDown) return false;
    int32 AppliedThisFrame = 0;
    while (!PendingLODQueue.IsEmpty() && AppliedThisFrame < MaxLODChangesPerFrame)
    {
        TPair<TWeakObjectPtr<AActor>, int32> Pair;
        PendingLODQueue.Dequeue(Pair);
        if (AActor* Actor = Pair.Key.Get())
        {
            // hysteresis
            const double Now = FPlatformTime::Seconds();
            const double* PrevT = LastChangeTime.Find(Actor);
            if (PrevT && (Now - *PrevT) < HysteresisSec)
                continue;                       // do not change LOD too frequently

            const int32 NewLOD = Pair.Value;
            TArray<UStaticMeshComponent*> SM;  Actor->GetComponents<UStaticMeshComponent>(SM);
            for (auto* C : SM) if (C) C->SetForcedLodModel(NewLOD);
            TArray<USkeletalMeshComponent*> SK; Actor->GetComponents<USkeletalMeshComponent>(SK);
            for (auto* C : SK) if (C) C->SetForcedLOD(NewLOD);

            LastLODMap.Add(Actor, NewLOD);
            LastChangeTime.Add(Actor, Now);
            ++AppliedThisFrame;
        }
    }




    TimeAccumulator += DeltaTime;
    if (TimeAccumulator < InferenceInterval) return true;
    TimeAccumulator = 0.f;
    if (!ModelSession) return true;
    if (bJobRunning) return true;

    VisibleSet.Reset();
    CandidateList.RemoveAll([](const TWeakObjectPtr<AActor>& W)
        {
            return !W.IsValid();
        });

    for (const TWeakObjectPtr<AActor>& Weak : CandidateList)
    {
        AActor* Actor = Weak.Get();
        if (!Actor)          continue; 
        if (!Actor->WasRecentlyRendered(0.f)) continue;
        VisibleSet.Add(Weak);
    }

    // load limitation
    constexpr int32 MaxActorsPerTick = 50;
    //TArray<AActor*> ActorsForML;  ActorsForML.Reserve(MaxActorsPerTick);
    TArray<FPreparedFeat> Batch;
    Batch.Reserve(AppliedThisFrame);

    if (VisibleSet.Num() > 0)
    {
        TArray<TWeakObjectPtr<AActor>> VisibleArray = VisibleSet.Array();
        for (int32 i = 0; i < VisibleArray.Num() && Batch.Num() < MaxActorsPerTick; ++i)
        {
            int32 RealIdx = (RoundRobinIndex + i) % VisibleArray.Num();
            if (AActor* A = VisibleArray[RealIdx].Get())
            {
                float Distance = FVector::Dist(A->GetActorLocation(), UGameplayStatics::GetPlayerController(CachedWorld, 0)->PlayerCameraManager->GetCameraLocation());
                float ScreenSize = UMLInferenceHelper::Get().GetActorScreenSize(A, CachedWorld);
                Batch.Add({ A, Distance, ScreenSize, GetCachedStats(A) });
            }
        }
        RoundRobinIndex = (RoundRobinIndex + Batch.Num()) % VisibleArray.Num();
    }

    //RunInferenceForActors(ActorsForML);
    StartAsyncInference(Batch);
    return true;
}

/*
 Examine the actors and gather the actors that are actually visible
 set only actors which changed their LOD
*/
void UMLManager::RunInferenceForActors(const TArray<AActor*>& Actors)
{
    if (Actors.Num() == 0) return;
    if (ModelSession == nullptr) return;

    //Distance, ScreenBound, NumTriangle, NumMatrial, MemoryUsage (5features)
    const int32 InputDim = 5;
    std::vector<float> InputData;
    InputData.resize(Actors.Num() * InputDim);

    // call PreProcessActor each actors
    for (int32 i = 0; i < Actors.Num(); i++)
    {
        AActor* Actor = Actors[i];
        if (!Actor) continue;

        std::vector<float> OneActorInput = UMLInferenceHelper::Get().PreProcessActor(Actor, CachedWorld, CachedViewInfo);
        for (int32 j = 0; j < InputDim; j++)
        {
            InputData[i * InputDim + j] = OneActorInput[j];
        }
    }

    // input Tensor
    int64_t BatchSize = (int64_t)Actors.Num();
    std::vector<int64_t> input_shape = { BatchSize, InputDim };
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        InputData.data(),
        InputData.size(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = { "input" };
    const char* output_names[] = { "output" };

    // inference
    std::vector<Ort::Value> output_tensors;
    try
    {
        output_tensors = ModelSession->Run(
            Ort::RunOptions{ nullptr },
            input_names, &input_tensor, 1,
            output_names, 1
        );
    }
    catch (const Ort::Exception& e)
    {
        UE_LOG(LogTemp, Error, TEXT("ONNX Runtime Exception: %s"), *FString(e.what()));
        return;
    }

    float* output_data = output_tensors.front().GetTensorMutableData<float>();

    // apply inference result
    // output data should have LOD in the order of actor
    for (int32 i = 0; i < Actors.Num(); i++)
    {
        AActor* Actor = Actors[i];
        if (!Actor) continue;

        //update LOD table
        float PredLOD = output_data[i];
        int LODIndex = FMath::Clamp(FMath::RoundToInt(PredLOD), 1, 5);
        int32* FoundLOD = LastLODMap.Find(Actor);
        if (!FoundLOD || *FoundLOD != LODIndex)
        {
            // call SetForcedLOD only when LOD has changed
            TArray<UStaticMeshComponent*> StaticMeshComponents;
            Actor->GetComponents<UStaticMeshComponent>(StaticMeshComponents);
            for (UStaticMeshComponent* StaticComp : StaticMeshComponents)
            {
                if (StaticComp)
                {
                    UE_LOG(LogTemp, Warning, TEXT("LODCHANGED!!"));
                    StaticComp->SetForcedLodModel(LODIndex);
                }
            }

            TArray<USkeletalMeshComponent*> SkelMeshComponents;
            Actor->GetComponents<USkeletalMeshComponent>(SkelMeshComponents);
            for (USkeletalMeshComponent* SkelComp : SkelMeshComponents)
            {
                if (SkelComp)
                {
                    UE_LOG(LogTemp, Warning, TEXT("LODCHANGED!!"));
                    SkelComp->SetForcedLOD(LODIndex);
                }
            }

            LastLODMap.Add(Actor, LODIndex);
        }
    }
}

void UMLManager::StartAsyncInference(const TArray<FPreparedFeat>& Batch)
{
    if (Batch.Num() == 0 || bShuttingDown) return;
    bJobRunning = true;

    AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask,
        [this, Batch]()
        {
            FInferenceResult Result;
        
            constexpr int32 InputDim = 5;
            std::vector<float> InputData;
            InputData.resize(Batch.Num() * InputDim);
        
            for (int32 i = 0; i < Batch.Num(); ++i)
            {
                const auto& F = Batch[i];
            
                InputData[i * InputDim + 0] = F.Dist;
                InputData[i * InputDim + 1] = F.Screen;
                InputData[i * InputDim + 2] = F.Stats.NumTriangles;
                InputData[i * InputDim + 3] = F.Stats.NumMaterials;
                InputData[i * InputDim + 4] = F.Stats.MemoryMB;
            }

            int64_t Batch_num = (int64_t)Batch.Num();
            std::vector<int64_t> Shape = { Batch_num, InputDim };
            Ort::MemoryInfo MemInfo = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
            Ort::Value InTensor = Ort::Value::CreateTensor<float>(
                MemInfo, InputData.data(), InputData.size(), Shape.data(), Shape.size());

            const char* InNames[] = { "input" };
            const char* OutNames[] = { "output" };
        
            std::vector<Ort::Value> Out;
            try
            {
                Out = ModelSession->Run(Ort::RunOptions{ nullptr }, InNames, &InTensor, 1, OutNames, 1);
            }
            catch (const Ort::Exception& E)
            {
                UE_LOG(LogTemp, Error, TEXT("ONNX Runtime 오류: %s"), *FString(E.what()));
            }

            float* OutData = Out.empty() ? nullptr : Out.front().GetTensorMutableData<float>();
        
            if (OutData)
            {
                for (int32 i = 0; i < Batch.Num(); ++i)
                {
                    if (AActor* Actor = Batch[i].Actor)
                    {
                        int32 LODIdx = FMath::Clamp(FMath::RoundToInt(OutData[i]), 1, 5);
                        int32 PrevLOD = LastLODMap.FindRef(Actor);

                        if (LODIdx != PrevLOD) Result.NewLODMap.Add(Actor, LODIdx);
                    }
                }
            }

            AsyncTask(ENamedThreads::GameThread,
                [this, Result = MoveTemp(Result)]() mutable
                {
                    for (auto& Pair : Result.NewLODMap)
                    {
                        PendingLODQueue.Enqueue(Pair);
                    }

                    bJobRunning = false;      // 다음 작업 예약 가능
                });
        });
}

FCachedMeshStats & UMLManager::GetCachedStats(AActor * Actor)
{
    FCachedMeshStats * Found = CachedStats.Find(Actor);
    if (Found) return *Found;

    FCachedMeshStats NewStats;
    TArray<UStaticMeshComponent*> SMComps;
    Actor->GetComponents<UStaticMeshComponent>(SMComps);
    for (UStaticMeshComponent* C : SMComps)
    {
        if (!C) continue;
        UStaticMesh * SM = C->GetStaticMesh();
        if (!SM) continue;
        NewStats.NumTriangles += SM->GetNumTriangles(0);
        NewStats.NumMaterials += SM->GetStaticMaterials().Num();
        NewStats.MemoryMB += SM->GetResourceSizeBytes(EResourceSizeMode::EstimatedTotal) / (1024.f * 1024.f);
    }

    CachedStats.Add(Actor, NewStats);
    return CachedStats[Actor];
}