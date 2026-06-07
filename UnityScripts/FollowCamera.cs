using UnityEngine;

public class FollowCamera : MonoBehaviour
{
    public Transform cameraTransform; // Arrastra aquí OVRCameraRig o CenterEyeAnchor
    public float distance = 1.5f;     // Distancia frente al usuario
    public float heightOffset = -0.2f; // Ligeramente por debajo del centro
    public float smoothSpeed = 2f;    // Suavidad del movimiento

    void Update()
    {
        if (cameraTransform == null) return;

        // Posición objetivo: delante de la cámara
        Vector3 targetPos = cameraTransform.position
                          + cameraTransform.forward * distance
                          + Vector3.up * heightOffset;

        // Movimiento suave
        transform.position = Vector3.Lerp(transform.position, targetPos,
                                          Time.deltaTime * smoothSpeed);

        // Mirar hacia el usuario
        transform.LookAt(cameraTransform);
        transform.Rotate(0, 180f, 0); // Girar para que la cara correcta mire al usuario
    }
}