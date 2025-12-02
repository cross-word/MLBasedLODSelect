// Copyright Epic Games, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Modules/ModuleInterface.h"
#include "MLManager.h"    
#include "Modules/ModuleManager.h"

class IMLBasedLODSelectorModule : public IModuleInterface
{
public:
    virtual void StartupModule() override;
    virtual void ShutdownModule() override;
    static UMLManager* NaniteMLManagerInstance;
    inline static UMLManager* GetMLManager()
    {
        return NaniteMLManagerInstance;
    }

private:
    TSharedPtr<class FMLViewExtension, ESPMode::ThreadSafe> ViewExtension;
    FDelegateHandle PostEngineInitHandle;

    void OnPostEngineInit();
};