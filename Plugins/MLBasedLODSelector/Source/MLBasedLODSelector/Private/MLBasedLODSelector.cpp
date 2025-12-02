// Copyright Epic Games, Inc. All Rights Reserved.

#include "MLBasedLODSelector.h"  
#include "MLViewExtension.h" 
#include "DataLogger.h"
#include "EngineUtils.h"
#include "Modules/ModuleManager.h"
#include "Engine/Engine.h"
#include "Delegates/Delegate.h"
#include "Engine/World.h"

IMPLEMENT_MODULE(IMLBasedLODSelectorModule, MLBasedLODSelector)
UMLManager* IMLBasedLODSelectorModule::NaniteMLManagerInstance = nullptr;

void IMLBasedLODSelectorModule::StartupModule()
{
    PostEngineInitHandle = FCoreDelegates::OnPostEngineInit.AddRaw(this, &IMLBasedLODSelectorModule::OnPostEngineInit);
    NaniteMLManagerInstance = NewObject<UMLManager>();
    NaniteMLManagerInstance->AddToRoot();

    // register actors each time a world is created
    FWorldDelegates::OnPostWorldInitialization.AddLambda(
        [](UWorld* World, const UWorld::InitializationValues&)
        {
            auto* Manager = IMLBasedLODSelectorModule::GetMLManager();
            if (!Manager) return;

            // register actors that already exist in the world
            for (TActorIterator<AActor> It(World); It; ++It)
            {
                AActor* A = *It;
                if (!A) continue;
                // register if component has staticmesh or skeletalmesh.
                if (A->FindComponentByClass<UStaticMeshComponent>() ||
                    A->FindComponentByClass<USkeletalMeshComponent>())
                {
                    Manager->RegisterCandidate(A);
                }
            }

            // register future actors
            World->AddOnActorSpawnedHandler(
                FOnActorSpawned::FDelegate::CreateLambda(
                    [Manager](AActor* NewActor)
                    {
                        Manager->RegisterCandidate(NewActor);
                    }));
        });
}

void IMLBasedLODSelectorModule::ShutdownModule()
{
    ViewExtension.Reset();
    if (NaniteMLManagerInstance && IsValid(NaniteMLManagerInstance))
    {
        NaniteMLManagerInstance->ShutdownModel();
        //NaniteMLManagerInstance->RemoveFromRoot();
    }
    FCoreDelegates::OnPostEngineInit.Remove(PostEngineInitHandle);
}

void IMLBasedLODSelectorModule::OnPostEngineInit()
{
    if (GEngine)
    {
        NaniteMLManagerInstance->InitializeModel();
        UDataLogger::Get().StartLogging();

        ViewExtension = FSceneViewExtensions::NewExtension<FMLViewExtension>();
        UE_LOG(LogTemp, Display, TEXT("MLLOD Initialized"));
    }
    else
    {
        UE_LOG(LogTemp, Error, TEXT("ERROR: Engine is empty"));
    }
}