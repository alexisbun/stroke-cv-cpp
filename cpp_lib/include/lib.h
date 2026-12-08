#ifdef __cplusplus
extern "C" {
#endif

long long nativeAttach(void *env, void *surface, int width, int height);
void nativeDetach(long long engineHandle);
double getEngineFps(long long engineHandle);
void initFaceMeshFromAsset(void* env_ptr, void* j_asset_manager, const char* asset_name);
void initGCNModelFromAsset(void* env_ptr, void* j_asset_manager, const char* asset_name);
void initMobileUNetFromAsset(void* env_ptr, void* j_asset_manager, const char* asset_name);
int getFaceTrackingState(void);

#ifdef __cplusplus
}
#endif

