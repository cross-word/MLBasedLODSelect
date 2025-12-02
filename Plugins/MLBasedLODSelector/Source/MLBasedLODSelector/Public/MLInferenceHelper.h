#pragma once

#include "CoreMinimal.h"

/*
 calculate the data needed for machine learning interferences
*/
class UMLInferenceHelper
{
public:
	static UMLInferenceHelper& Get();
	std::vector<float> PreProcessActor(AActor* Actor, UWorld* World, const FMinimalViewInfo& ViewInfo);
	std::vector<float> PreProcessActor(AActor* Actor, UWorld* World);
	float GetActorScreenSize(AActor* TargetActor, UWorld* World);
private:
	float GetNumTriangle(AActor* Actor);
	float GetNumMaterial(AActor* Actor);
	float GetMemoryUsage(AActor* Actor);
};